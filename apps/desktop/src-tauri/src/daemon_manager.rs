use std::fmt;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::panic::PanicController;

pub const DEFAULT_LOOPBACK_HOST: &str = "127.0.0.1";
pub const SESSION_TOKEN_ENV: &str = "MAGIC_POINTER_SESSION_TOKEN";
pub const DAEMON_HOST_ENV: &str = "MAGIC_POINTER_HOST";
pub const DAEMON_PORT_ENV: &str = "MAGIC_POINTER_PORT";
pub const DEFAULT_UVICORN_TARGET: &str = "magic_daemon.server:create_app_from_env";
pub const BOOTSTRAP_SCRIPT_REL: &str = "scripts/bootstrap.py";
const TOKEN_BYTES: usize = 32;

/// Connection and lifecycle metadata exposed to the overlay frontend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonInfo {
    pub host: String,
    pub port: u16,
    pub token: String,
    pub http_url: String,
    pub ws_url: String,
    pub running: bool,
}

/// Configuration for launching the local Python AI daemon subprocess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonLaunchConfig {
    pub working_dir: PathBuf,
    pub custom_python: Option<PathBuf>,
    pub port: Option<u16>,
}

impl Default for DaemonLaunchConfig {
    fn default() -> Self {
        Self {
            working_dir: default_daemon_dir(),
            custom_python: None,
            port: None,
        }
    }
}

/// Pure launch specification built before spawning the daemon process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonLaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub current_dir: PathBuf,
}

/// Errors produced by `DaemonManager`.
#[derive(Debug)]
pub enum DaemonError {
    Entropy(String),
    Io(std::io::Error),
}

impl fmt::Display for DaemonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entropy(msg) => write!(f, "failed to generate CSPRNG session token: {msg}"),
            Self::Io(err) => write!(f, "daemon I/O error: {err}"),
        }
    }
}

impl std::error::Error for DaemonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Entropy(_) => None,
        }
    }
}

impl From<std::io::Error> for DaemonError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Generates a 256-bit random hex session token from the OS CSPRNG.
pub fn generate_session_token() -> Result<String, DaemonError> {
    let mut bytes = [0_u8; TOKEN_BYTES];
    getrandom::fill(&mut bytes).map_err(|e| DaemonError::Entropy(e.to_string()))?;

    let mut hex = String::with_capacity(TOKEN_BYTES * 2);
    for byte in bytes {
        use fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Allocates an available TCP port strictly on loopback `127.0.0.1`.
pub fn find_free_loopback_port() -> Result<u16, DaemonError> {
    let listener = TcpListener::bind((DEFAULT_LOOPBACK_HOST, 0))?;
    Ok(listener.local_addr()?.port())
}

/// Returns `true` when the managed `.venv` Python binary exists under `working_dir`.
pub fn venv_python_exists(working_dir: &Path) -> bool {
    #[cfg(windows)]
    let candidate = working_dir.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let candidate = working_dir.join(".venv").join("bin").join("python");
    candidate.is_file()
}

/// Builds the subprocess spec to run `scripts/bootstrap.py` when `custom_python`
/// is unset and the virtual environment is missing or broken.
///
/// Returns `None` when `config.custom_python` is configured, bypassing bootstrap.
pub fn build_bootstrap_command(config: &DaemonLaunchConfig) -> Option<DaemonLaunchSpec> {
    if config.custom_python.is_some() {
        return None;
    }

    let venv_dir = config.working_dir.join(".venv");
    Some(DaemonLaunchSpec {
        program: PathBuf::from("uv"),
        args: vec![
            "run".to_string(),
            "--no-project".to_string(),
            "python".to_string(),
            BOOTSTRAP_SCRIPT_REL.to_string(),
            "--venv-dir".to_string(),
            venv_dir.to_string_lossy().to_string(),
            "--json".to_string(),
        ],
        env: Vec::new(),
        current_dir: config.working_dir.clone(),
    })
}

/// Builds the subprocess launch spec for either a user-supplied Python binary
/// or the default `uv run uvicorn` environment.
///
/// The session token is passed via environment variable (`MAGIC_POINTER_SESSION_TOKEN`)
/// rather than command-line arguments to keep it out of process listings.
pub fn build_launch_spec(
    config: &DaemonLaunchConfig,
    port: u16,
    token: &str,
) -> DaemonLaunchSpec {
    let port_str = port.to_string();
    let (program, args) = match &config.custom_python {
        Some(python_bin) => (
            python_bin.clone(),
            vec![
                "-m".to_string(),
                "uvicorn".to_string(),
                DEFAULT_UVICORN_TARGET.to_string(),
                "--factory".to_string(),
                "--host".to_string(),
                DEFAULT_LOOPBACK_HOST.to_string(),
                "--port".to_string(),
                port_str.clone(),
            ],
        ),
        None => (
            PathBuf::from("uv"),
            vec![
                "run".to_string(),
                "uvicorn".to_string(),
                DEFAULT_UVICORN_TARGET.to_string(),
                "--factory".to_string(),
                "--host".to_string(),
                DEFAULT_LOOPBACK_HOST.to_string(),
                "--port".to_string(),
                port_str.clone(),
            ],
        ),
    };

    let env = vec![
        (SESSION_TOKEN_ENV.to_string(), token.to_string()),
        (DAEMON_HOST_ENV.to_string(), DEFAULT_LOOPBACK_HOST.to_string()),
        (DAEMON_PORT_ENV.to_string(), port_str),
    ];

    DaemonLaunchSpec {
        program,
        args,
        env,
        current_dir: config.working_dir.clone(),
    }
}

fn default_daemon_dir() -> PathBuf {
    let candidates = [
        Path::new("services/ai-daemon"),
        Path::new("../../services/ai-daemon"),
        Path::new("../../../services/ai-daemon"),
    ];
    for candidate in candidates {
        if candidate.is_dir() {
            return candidate.to_path_buf();
        }
    }
    PathBuf::from(".")
}

fn make_daemon_info(port: u16, token: String, running: bool) -> DaemonInfo {
    DaemonInfo {
        host: DEFAULT_LOOPBACK_HOST.to_string(),
        port,
        http_url: format!("http://{DEFAULT_LOOPBACK_HOST}:{port}"),
        ws_url: format!("ws://{DEFAULT_LOOPBACK_HOST}:{port}/ws"),
        token,
        running,
    }
}

/// Manages the authenticated localhost Python AI daemon subprocess and session credentials.
pub struct DaemonManager {
    config: Mutex<DaemonLaunchConfig>,
    info: Mutex<DaemonInfo>,
    child: Mutex<Option<Child>>,
}

impl DaemonManager {
    pub fn new(config: DaemonLaunchConfig) -> Result<Self, DaemonError> {
        let token = generate_session_token()?;
        let port = match config.port {
            Some(p) if p > 0 => p,
            _ => find_free_loopback_port()?,
        };
        let info = make_daemon_info(port, token, false);

        Ok(Self {
            config: Mutex::new(config),
            info: Mutex::new(info),
            child: Mutex::new(None),
        })
    }

    pub fn with_defaults() -> Result<Self, DaemonError> {
        Self::new(DaemonLaunchConfig::default())
    }

    /// Returns current daemon connection info, refreshing `running` from the child process.
    pub fn info(&self) -> DaemonInfo {
        let mut is_running = false;
        {
            let mut child_guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(child) = child_guard.as_mut() {
                match child.try_wait() {
                    Ok(None) => is_running = true,
                    Ok(Some(_)) | Err(_) => {
                        *child_guard = None;
                    }
                }
            }
        }

        let mut info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
        info_guard.running = is_running;
        info_guard.clone()
    }

    /// Resolves the exact launch specification reusing the port selected in `new()`
    /// (only allocating a fresh ephemeral port if the stored port is `0`).
    pub fn launch_spec(&self) -> Result<DaemonLaunchSpec, DaemonError> {
        let config = self
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (existing_port, token) = {
            let info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
            (info_guard.port, info_guard.token.clone())
        };
        let port = if existing_port > 0 {
            existing_port
        } else {
            match config.port {
                Some(p) if p > 0 => p,
                _ => find_free_loopback_port()?,
            }
        };
        if port != existing_port {
            let mut info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
            *info_guard = make_daemon_info(port, token.clone(), info_guard.running);
        }
        Ok(build_launch_spec(&config, port, &token))
    }

    /// Launches the daemon process on `127.0.0.1:<port>`, reusing the port selected in `new()`.
    pub fn start(&self) -> Result<DaemonInfo, DaemonError> {
        let mut child_guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(child) = child_guard.as_mut() {
            if let Ok(None) = child.try_wait() {
                let mut info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
                info_guard.running = true;
                return Ok(info_guard.clone());
            }
            *child_guard = None;
        }

        let config = self
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if !venv_python_exists(&config.working_dir)
            && config.working_dir.join(BOOTSTRAP_SCRIPT_REL).is_file()
        {
            if let Some(bootstrap) = build_bootstrap_command(&config) {
                let status = Command::new(&bootstrap.program)
                    .args(&bootstrap.args)
                    .current_dir(&bootstrap.current_dir)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::inherit())
                    .status()?;
                if !status.success() {
                    return Err(DaemonError::Io(std::io::Error::other(format!(
                        "daemon bootstrap exited with status {status}"
                    ))));
                }
            }
        }

        let spec = self.launch_spec()?;
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&spec.current_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        for (key, value) in &spec.env {
            cmd.env(key, value);
        }

        let child = cmd.spawn()?;
        *child_guard = Some(child);

        let mut info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
        info_guard.running = true;
        Ok(info_guard.clone())
    }

    /// Stops the daemon subprocess if running.
    pub fn stop(&self) -> Result<(), DaemonError> {
        let mut child_guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut child) = child_guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let mut info_guard = self.info.lock().unwrap_or_else(|e| e.into_inner());
        info_guard.running = false;
        Ok(())
    }

    /// Syncs the current daemon target onto `panic_controller` and triggers abort.
    pub fn abort(&self, panic_controller: &PanicController) {
        let info = self.info();
        panic_controller.set_daemon_target(info.port, info.token);
        panic_controller.trigger_abort();
    }
}

impl Drop for DaemonManager {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_session_token_is_random_csprng_hex() {
        let t1 = generate_session_token().unwrap();
        let t2 = generate_session_token().unwrap();
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert_ne!(t1, t2);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn test_find_free_loopback_port_returns_nonzero_port() {
        let port = find_free_loopback_port().unwrap();
        assert!(port > 0);
    }

    #[test]
    fn test_build_launch_spec_uses_uv_or_custom_python_and_env_token() {
        let default_cfg = DaemonLaunchConfig {
            working_dir: PathBuf::from("/tmp/daemon"),
            custom_python: None,
            port: None,
        };
        let uv_spec = build_launch_spec(&default_cfg, 9123, "secret-abc");
        assert_eq!(uv_spec.program, PathBuf::from("uv"));
        assert_eq!(
            uv_spec.args,
            vec![
                "run",
                "uvicorn",
                DEFAULT_UVICORN_TARGET,
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "9123",
            ]
        );
        // Token must live in env, never argv.
        assert!(!uv_spec.args.iter().any(|a| a.contains("secret-abc")));
        assert!(uv_spec
            .env
            .contains(&(SESSION_TOKEN_ENV.to_string(), "secret-abc".to_string())));

        let py_cfg = DaemonLaunchConfig {
            working_dir: PathBuf::from("/tmp/daemon"),
            custom_python: Some(PathBuf::from("/opt/venv/bin/python3")),
            port: Some(9456),
        };
        let py_spec = build_launch_spec(&py_cfg, 9456, "secret-xyz");
        assert_eq!(py_spec.program, PathBuf::from("/opt/venv/bin/python3"));
        assert_eq!(py_spec.args[0], "-m");
        assert_eq!(py_spec.args[1], "uvicorn");
        assert!(!py_spec.args.iter().any(|a| a.contains("secret-xyz")));
        assert!(py_spec
            .env
            .contains(&(SESSION_TOKEN_ENV.to_string(), "secret-xyz".to_string())));
    }

    #[test]
    fn test_daemon_manager_info_binds_loopback_urls() {
        let manager = DaemonManager::new(DaemonLaunchConfig::default()).unwrap();
        let info = manager.info();
        assert_eq!(info.host, "127.0.0.1");
        assert!(info.port > 0);
        assert_eq!(info.token.len(), 64);
        assert_eq!(info.http_url, format!("http://127.0.0.1:{}", info.port));
        assert_eq!(info.ws_url, format!("ws://127.0.0.1:{}/ws", info.port));
        assert!(!info.running);
    }

    #[test]
    fn test_daemon_manager_reuses_port_between_new_and_launch_spec() {
        let manager = DaemonManager::new(DaemonLaunchConfig::default()).unwrap();
        let info = manager.info();
        let spec = manager.launch_spec().unwrap();
        let port_str = info.port.to_string();

        let port_arg_idx = spec.args.iter().position(|a| a == "--port").unwrap();
        assert_eq!(spec.args[port_arg_idx + 1], port_str);
        assert!(spec
            .env
            .contains(&(DAEMON_PORT_ENV.to_string(), port_str.clone())));
        assert!(spec
            .env
            .contains(&(SESSION_TOKEN_ENV.to_string(), info.token.clone())));
        assert_eq!(manager.info().port, info.port);
    }

    #[test]
    fn test_build_bootstrap_command_and_custom_python_bypass() {
        let default_cfg = DaemonLaunchConfig {
            working_dir: PathBuf::from("/tmp/magic-daemon"),
            custom_python: None,
            port: None,
        };
        let bootstrap = build_bootstrap_command(&default_cfg)
            .expect("bootstrap command must be constructed when custom_python is unset");
        assert_eq!(bootstrap.program, PathBuf::from("uv"));
        assert_eq!(bootstrap.current_dir, PathBuf::from("/tmp/magic-daemon"));
        assert!(bootstrap.args.contains(&"scripts/bootstrap.py".to_string()));
        assert!(bootstrap.args.contains(&"--venv-dir".to_string()));
        assert!(bootstrap
            .args
            .contains(&"/tmp/magic-daemon/.venv".to_string()));
        assert!(bootstrap.args.contains(&"--json".to_string()));
        assert!(bootstrap.env.is_empty());

        let custom_cfg = DaemonLaunchConfig {
            working_dir: PathBuf::from("/tmp/magic-daemon"),
            custom_python: Some(PathBuf::from("/opt/custom/bin/python3")),
            port: None,
        };
        assert!(
            build_bootstrap_command(&custom_cfg).is_none(),
            "custom_python must bypass bootstrap command"
        );
    }
}
