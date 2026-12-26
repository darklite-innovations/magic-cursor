use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_ABORT_TIMEOUT: Duration = Duration::from_millis(200);
const LOOPBACK_HOSTS: &[&str] = &["127.0.0.1", "::1", "localhost"];

/// Loopback target used to notify the local Python AI daemon on panic abort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonAbortTarget {
    pub host: String,
    pub port: u16,
    pub token: String,
}

type AbortCallback = Arc<dyn Fn() + Send + Sync>;

/// Low-latency panic controller that sets an atomic abort flag, dispatches a
/// non-blocking bounded `POST /abort` request to the local daemon, and invokes
/// any registered abort callback without holding internal locks.
pub struct PanicController {
    aborted: AtomicBool,
    callback: Mutex<Option<AbortCallback>>,
    daemon_target: Mutex<Option<DaemonAbortTarget>>,
    abort_timeout: Duration,
}

impl Default for PanicController {
    fn default() -> Self {
        Self::new()
    }
}

impl PanicController {
    pub fn new() -> Self {
        Self {
            aborted: AtomicBool::new(false),
            callback: Mutex::new(None),
            daemon_target: Mutex::new(None),
            abort_timeout: DEFAULT_ABORT_TIMEOUT,
        }
    }

    pub fn with_callback<F>(callback: F) -> Self
    where
        F: Fn() + Send + Sync + 'static,
    {
        let controller = Self::new();
        controller.set_callback(callback);
        controller
    }

    pub fn set_callback<F>(&self, callback: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        let mut guard = self.callback.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(Arc::new(callback));
    }

    pub fn set_daemon_target(&self, port: u16, token: String) {
        self.set_daemon_target_with_host("127.0.0.1", port, token);
    }

    pub fn set_daemon_target_with_host(&self, host: &str, port: u16, token: String) {
        let mut guard = self
            .daemon_target
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(DaemonAbortTarget {
            host: host.to_string(),
            port,
            token,
        });
    }

    pub fn clear_daemon_target(&self) {
        let mut guard = self
            .daemon_target
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    pub fn daemon_target(&self) -> Option<DaemonAbortTarget> {
        self.daemon_target
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    pub fn reset(&self) {
        self.aborted.store(false, Ordering::Release);
    }

    /// Triggers an immediate abort:
    /// 1. Sets the atomic flag first (`SeqCst`).
    /// 2. Spawns a detached thread to send a bounded `POST /abort` to the daemon.
    /// 3. Invokes the registered abort callback outside internal locks.
    pub fn trigger_abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);

        let target = self
            .daemon_target
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(target) = target {
            let timeout = self.abort_timeout;
            std::thread::spawn(move || {
                let _ = send_abort_request(&target.host, target.port, &target.token, timeout);
            });
        }

        let callback = self
            .callback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cb) = callback {
            cb();
        }
    }
}

/// Validates that a host string is strictly loopback.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().to_ascii_lowercase();
    LOOPBACK_HOSTS.contains(&trimmed.as_str())
}

/// Sends a bounded HTTP/1.1 `POST /abort` request strictly to a loopback daemon.
pub fn send_abort_request(
    host: &str,
    port: u16,
    token: &str,
    timeout: Duration,
) -> std::io::Result<u16> {
    if !is_loopback_host(host) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to send daemon abort token to non-loopback host '{host}'"),
        ));
    }

    let normalized_host = host.trim();
    let addr = (normalized_host, port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AddrNotAvailable,
                format!("could not resolve loopback host '{normalized_host}:{port}'"),
            )
        })?;

    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let host_header = if normalized_host.contains(':') {
        format!("[{normalized_host}]:{port}")
    } else {
        format!("{normalized_host}:{port}")
    };

    let request = format!(
        "POST /abort HTTP/1.1\r\nHost: {host_header}\r\nAuthorization: Bearer {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    stream.flush()?;

    let mut buf = [0_u8; 512];
    let n = stream.read(&mut buf)?;
    let response = String::from_utf8_lossy(&buf[..n]);
    parse_http_status_code(&response).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "daemon returned malformed HTTP response for POST /abort",
        )
    })
}

fn parse_http_status_code(response: &str) -> Option<u16> {
    let first_line = response.lines().next()?;
    let mut parts = first_line.split_whitespace();
    let _version = parts.next()?;
    parts.next()?.parse::<u16>().ok()
}

/// Spawns a background global keyboard listener invoking `trigger_abort()` on `Esc`.
#[cfg(feature = "global-hook")]
pub fn start_esc_panic_hook(controller: Arc<PanicController>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let callback = move |event: rdev::Event| {
            if let rdev::EventType::KeyPress(rdev::Key::Escape) = event.event_type {
                controller.trigger_abort();
            }
        };
        if let Err(err) = rdev::listen(callback) {
            eprintln!("magic-pointer: global Esc hook exited with error: {err:?}");
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::time::Instant;

    #[test]
    fn test_panic_controller_sets_flag_under_50ms() {
        let controller = PanicController::new();
        assert!(!controller.is_aborted());

        let start = Instant::now();
        controller.trigger_abort();
        let elapsed = start.elapsed();

        assert!(controller.is_aborted(), "abort flag must be set");
        assert!(
            elapsed < Duration::from_millis(50),
            "trigger_abort took {elapsed:?}, expected < 50ms"
        );
    }

    #[test]
    fn test_panic_controller_invokes_callback_and_resets() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let controller = Arc::new(PanicController::new());
        let controller_ref = Arc::clone(&controller);
        // Verify callback can read is_aborted() without deadlocking.
        controller.set_callback(move || {
            assert!(controller_ref.is_aborted());
            calls_ref.fetch_add(1, Ordering::SeqCst);
        });

        controller.trigger_abort();
        assert!(controller.is_aborted());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        controller.reset();
        assert!(!controller.is_aborted());
    }

    #[test]
    fn test_panic_controller_sends_authenticated_abort_post() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();

        let server = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0_u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let _ = tx.send(req);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 18\r\nConnection: close\r\n\r\n{\"status\":\"aborted\"}",
                );
            }
        });

        let controller = PanicController::new();
        controller.set_daemon_target(port, "test-session-token".to_string());

        let start = Instant::now();
        controller.trigger_abort();
        let elapsed = start.elapsed();

        assert!(controller.is_aborted());
        assert!(
            elapsed < Duration::from_millis(50),
            "trigger_abort with daemon target took {elapsed:?}, expected < 50ms"
        );

        let received = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        let lower = received.to_ascii_lowercase();
        assert!(received.starts_with("POST /abort HTTP/1.1\r\n"));
        assert!(lower.contains("authorization: bearer test-session-token\r\n"));

        server.join().unwrap();
    }

    #[test]
    fn test_send_abort_request_rejects_non_loopback_host() {
        let err = send_abort_request("example.com", 8765, "tok", Duration::from_millis(100))
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}
