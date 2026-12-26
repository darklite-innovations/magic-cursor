use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::{
    normalized_to_physical, resolve_monitor, resolve_point, ActiveWindowInfo, InputAction,
    MonitorBounds, OsBridge, OsBridgeError, PermissionStatus, ScreenCapture,
};

static CAPTURE_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Formats an ImageMagick `import -crop` geometry string with signed offsets.
pub fn format_import_crop_geometry(monitor: &MonitorBounds) -> String {
    format!(
        "{}x{}{:+}{:+}",
        monitor.width, monitor.height, monitor.x, monitor.y
    )
}

fn unique_capture_temp_path(prefix: &str) -> PathBuf {
    let seq = CAPTURE_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}-{}-{seq}.png", std::process::id()))
}

/// Capability and restriction flags for Linux Wayland sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaylandCapability {
    pub is_wayland: bool,
    pub ydotool_ready: bool,
    pub compositor: String,
    pub placement_restricted: bool,
}

/// Diagnostic result for Wayland `ydotool` + `udev` (`/dev/uinput`) setup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UdevSetupStatus {
    pub uinput_exists: bool,
    pub uinput_writable: bool,
    pub ydotool_binary_found: bool,
    pub socket_path: Option<String>,
    pub setup_hint: String,
}

/// Pure Wayland capability detector accepting explicit env values for deterministic testing.
pub fn detect_wayland_status_from_env(
    wayland_display: Option<&str>,
    desktop_env: Option<&str>,
    ydotool_socket: Option<&str>,
) -> WaylandCapability {
    let is_wayland = wayland_display
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);

    let raw_desktop = desktop_env.map(str::trim).unwrap_or("");
    let compositor = if !is_wayland {
        if raw_desktop.is_empty() {
            "x11".to_string()
        } else {
            raw_desktop.to_string()
        }
    } else if raw_desktop.is_empty() {
        "unknown".to_string()
    } else {
        raw_desktop.to_string()
    };

    let lower_comp = compositor.to_ascii_lowercase();
    let placement_restricted = is_wayland
        && (lower_comp.contains("gnome")
            || lower_comp.contains("mutter")
            || lower_comp.contains("ubuntu")
            || lower_comp.contains("cinnamon")
            || lower_comp.contains("budgie")
            || lower_comp == "unknown");

    let ydotool_ready = ydotool_socket
        .map(|p| !p.trim().is_empty() && is_usable_ydotool_socket(Path::new(p)))
        .unwrap_or(false);

    WaylandCapability {
        is_wayland,
        ydotool_ready,
        compositor,
        placement_restricted,
    }
}

/// Inspects the current Linux session environment for Wayland and `ydotool` socket readiness.
pub fn detect_wayland_status() -> WaylandCapability {
    let wayland_display = std::env::var("WAYLAND_DISPLAY").ok().or_else(|| {
        let session = std::env::var("XDG_SESSION_TYPE").ok()?;
        if session.eq_ignore_ascii_case("wayland") {
            Some("wayland".to_string())
        } else {
            None
        }
    });

    let desktop_env = std::env::var("XDG_CURRENT_DESKTOP")
        .ok()
        .or_else(|| std::env::var("XDG_SESSION_DESKTOP").ok())
        .or_else(|| {
            if std::env::var_os("SWAYSOCK").is_some() {
                Some("Sway".to_string())
            } else if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
                Some("Hyprland".to_string())
            } else {
                None
            }
        });

    let discovered_socket = find_ydotool_socket();

    detect_wayland_status_from_env(
        wayland_display.as_deref(),
        desktop_env.as_deref(),
        discovered_socket.as_deref(),
    )
}

fn is_usable_ydotool_socket(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if !meta.file_type().is_socket() {
            return false;
        }
        std::os::unix::net::UnixStream::connect(path).is_ok()
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn ydotool_socket_candidates(
    explicit: Option<&str>,
    runtime_dir: Option<&str>,
) -> Vec<String> {
    if let Some(exp) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return vec![exp.to_string()];
    }
    let mut candidates = vec![
        "/tmp/.ydotool_socket".to_string(),
        "/run/ydotoold/socket".to_string(),
    ];
    if let Some(dir) = runtime_dir.map(str::trim).filter(|s| !s.is_empty()) {
        candidates.push(format!("{dir}/.ydotool_socket"));
    }
    candidates
}

fn find_ydotool_socket() -> Option<String> {
    let explicit = std::env::var("YDOTOOL_SOCKET").ok();
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").ok();
    ydotool_socket_candidates(explicit.as_deref(), runtime_dir.as_deref())
        .into_iter()
        .find(|path| is_usable_ydotool_socket(Path::new(path)))
}

fn apply_ydotool_socket_env<'a>(cmd: &'a mut Command, socket: Option<&str>) -> &'a mut Command {
    if let Some(sock) = socket.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.env("YDOTOOL_SOCKET", sock);
    }
    cmd
}

/// Checks `/dev/uinput`, `ydotool` CLI availability, and socket presence for Wayland input setup.
pub fn check_ydotool_udev_setup() -> UdevSetupStatus {
    let uinput = Path::new("/dev/uinput");
    let uinput_exists = uinput.exists();
    let uinput_writable = uinput_exists
        && std::fs::OpenOptions::new()
            .write(true)
            .open(uinput)
            .is_ok();
    let ydotool_binary_found = command_exists("ydotool");
    let socket_path = find_ydotool_socket();

    let setup_hint = if socket_path.is_some() && ydotool_binary_found {
        "ydotool daemon and socket ready".to_string()
    } else {
        "Install ydotool, add udev rule `KERNEL==\"uinput\", MODE=\"0660\", GROUP=\"input\"`, add user to `input` group, and start `ydotoold`."
            .to_string()
    };

    UdevSetupStatus {
        uinput_exists,
        uinput_writable,
        ydotool_binary_found,
        socket_path,
        setup_hint,
    }
}

fn command_exists(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Parses `xrandr --query` stdout into `MonitorBounds` entries.
pub fn parse_xrandr_monitors(output: &str) -> Vec<MonitorBounds> {
    let mut monitors = Vec::new();
    for line in output.lines() {
        if !line.contains(" connected") {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(id) = parts.next() else {
            continue;
        };
        for token in parts {
            // Match geometry token like `1920x1080+0+0` or `2560x1440+1920+0`
            if let Some((wh, xy)) = token.split_once('+') {
                if let (Some((w_str, h_str)), Some((x_str, y_str))) =
                    (wh.split_once('x'), xy.split_once('+'))
                {
                    if let (Ok(width), Ok(height), Ok(x), Ok(y)) = (
                        w_str.parse::<u32>(),
                        h_str.parse::<u32>(),
                        x_str.parse::<i32>(),
                        y_str.parse::<i32>(),
                    ) {
                        monitors.push(MonitorBounds {
                            id: id.to_string(),
                            x,
                            y,
                            width,
                            height,
                            scale_factor: 1.0,
                        });
                        break;
                    }
                }
            }
        }
    }
    monitors
}

/// Linux implementation supporting both X11 (`enigo`/`xcap`/`xprop`) and Wayland (`ydotool`/`grim`).
#[derive(Debug, Default)]
pub struct LinuxOsBridge;

impl LinuxOsBridge {
    pub fn new() -> Self {
        Self
    }

    fn inject_wayland(&self, monitors: &[MonitorBounds], action: &InputAction) -> Result<(), OsBridgeError> {
        let socket = find_ydotool_socket();
        let Some(socket_path) = socket.as_deref() else {
            let setup = check_ydotool_udev_setup();
            return Err(OsBridgeError::PermissionDenied(format!(
                "Wayland synthetic input requires ydotool daemon: {}",
                setup.setup_hint
            )));
        };

        let run_ydotool = |args: &[&str]| -> Result<(), OsBridgeError> {
            let mut cmd = Command::new("ydotool");
            cmd.args(args);
            apply_ydotool_socket_env(&mut cmd, Some(socket_path));
            let output = cmd.output()?;
            if output.status.success() {
                Ok(())
            } else {
                Err(OsBridgeError::InjectionFailed(format!(
                    "ydotool failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                )))
            }
        };

        match action {
            InputAction::Move { target } => {
                let (px, py) = resolve_point(monitors, target)?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &px.to_string(),
                    "-y",
                    &py.to_string(),
                ])
            }
            InputAction::Click { target } => {
                let (px, py) = resolve_point(monitors, target)?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &px.to_string(),
                    "-y",
                    &py.to_string(),
                ])?;
                run_ydotool(&["click", "0xC0"])
            }
            InputAction::DoubleClick { target } => {
                let (px, py) = resolve_point(monitors, target)?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &px.to_string(),
                    "-y",
                    &py.to_string(),
                ])?;
                run_ydotool(&["click", "--repeat", "2", "0xC0"])
            }
            InputAction::RightClick { target } => {
                let (px, py) = resolve_point(monitors, target)?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &px.to_string(),
                    "-y",
                    &py.to_string(),
                ])?;
                run_ydotool(&["click", "0xC1"])
            }
            InputAction::Drag { from, to } => {
                let (fx, fy) = resolve_point(monitors, from)?;
                let (tx, ty) = resolve_point(monitors, to)?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &fx.to_string(),
                    "-y",
                    &fy.to_string(),
                ])?;
                run_ydotool(&["click", "0x40"])?;
                run_ydotool(&[
                    "mousemove",
                    "--absolute",
                    "-x",
                    &tx.to_string(),
                    "-y",
                    &ty.to_string(),
                ])?;
                run_ydotool(&["click", "0x80"])
            }
            InputAction::Scroll {
                target,
                delta_x,
                delta_y,
            } => {
                if let Some(point) = target {
                    let (px, py) = resolve_point(monitors, point)?;
                    run_ydotool(&[
                        "mousemove",
                        "--absolute",
                        "-x",
                        &px.to_string(),
                        "-y",
                        &py.to_string(),
                    ])?;
                }
                if *delta_y != 0 {
                    run_ydotool(&["mousemove", "--wheel", "-y", &delta_y.to_string()])?;
                }
                if *delta_x != 0 {
                    run_ydotool(&["mousemove", "--wheel", "-x", &delta_x.to_string()])?;
                }
                Ok(())
            }
            InputAction::Type { text } => run_ydotool(&["type", "--", text]),
            InputAction::Hotkey { keys } => {
                if keys.is_empty() {
                    return Ok(());
                }
                let joined = keys.join("+");
                Err(OsBridgeError::Unsupported(format!(
                    "Wayland ydotool keycode mapping for hotkey '{joined}' requires keycode table"
                )))
            }
        }
    }
}

impl OsBridge for LinuxOsBridge {
    fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError> {
        #[cfg(feature = "native-capture")]
        {
            if let Ok(xcap_mons) = xcap::Monitor::all() {
                if !xcap_mons.is_empty() {
                    return Ok(xcap_mons
                        .into_iter()
                        .enumerate()
                        .map(|(idx, m)| MonitorBounds {
                            id: m.name().unwrap_or_else(|_| format!("display-{idx}")),
                            x: m.x().unwrap_or(0),
                            y: m.y().unwrap_or(0),
                            width: m.width().unwrap_or(0),
                            height: m.height().unwrap_or(0),
                            scale_factor: f64::from(m.scale_factor().unwrap_or(1.0)),
                        })
                        .collect());
                }
            }
        }

        if let Ok(out) = Command::new("xrandr").arg("--query").output() {
            if out.status.success() {
                let parsed = parse_xrandr_monitors(&String::from_utf8_lossy(&out.stdout));
                if !parsed.is_empty() {
                    return Ok(parsed);
                }
            }
        }

        Err(OsBridgeError::CaptureFailed(
            "no Linux display monitors available (headless or missing xrandr/xcap)".to_string(),
        ))
    }

    fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError> {
        let cap = detect_wayland_status();
        if !cap.is_wayland {
            let root_out = Command::new("xprop")
                .args(["-root", "_NET_ACTIVE_WINDOW"])
                .output()
                .map_err(|e| {
                    OsBridgeError::Unsupported(format!("xprop unavailable for active_window: {e}"))
                })?;

            if !root_out.status.success() {
                return Err(OsBridgeError::CaptureFailed(
                    "xprop _NET_ACTIVE_WINDOW failed".to_string(),
                ));
            }
            let root_text = String::from_utf8_lossy(&root_out.stdout);
            let win_id = root_text
                .split_whitespace()
                .last()
                .filter(|s| s.starts_with("0x") && *s != "0x0")
                .ok_or_else(|| OsBridgeError::CaptureFailed("no active X11 window".to_string()))?;

            let prop_out = Command::new("xprop")
                .args(["-id", win_id, "_NET_WM_NAME", "WM_NAME", "WM_CLASS", "_NET_WM_PID"])
                .output()?;
            let prop_text = String::from_utf8_lossy(&prop_out.stdout);
            return Ok(parse_xprop_window(&prop_text));
        }

        if let Ok(out) = Command::new("hyprctl").args(["activewindow", "-j"]).output() {
            if out.status.success() {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    return Ok(ActiveWindowInfo {
                        app_name: v["class"].as_str().unwrap_or("unknown").to_string(),
                        window_title: v["title"].as_str().unwrap_or("").to_string(),
                        process_id: v["pid"].as_u64().map(|p| p as u32),
                        monitor_id: None,
                    });
                }
            }
        }

        Err(OsBridgeError::Unsupported(format!(
            "active_window inspection is restricted on Wayland compositor '{}'",
            cap.compositor
        )))
    }

    fn capture_monitor(&self, monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
        #[cfg(feature = "native-capture")]
        {
            return super::capture_with_xcap(monitor_id);
        }

        #[cfg(not(feature = "native-capture"))]
        {
            let monitors = self.monitors()?;
            let monitor = resolve_monitor(&monitors, monitor_id)?.clone();
            let tmp_path = unique_capture_temp_path("magic-pointer-cap");
            let tmp_str = tmp_path.to_string_lossy().to_string();

            let cap = detect_wayland_status();
            let status = if cap.is_wayland {
                let geom = format!("{},{} {}x{}", monitor.x, monitor.y, monitor.width, monitor.height);
                Command::new("grim").args(["-g", &geom, &tmp_str]).status()
            } else {
                let crop = format_import_crop_geometry(&monitor);
                Command::new("import")
                    .args(["-window", "root", "-crop", &crop, &tmp_str])
                    .status()
            };

            let ok = status.map(|s| s.success()).unwrap_or(false);
            if !ok {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(OsBridgeError::CaptureFailed(
                    "screen capture unavailable (enable `native-capture` or install grim/imagemagick)"
                        .to_string(),
                ));
            }
            let bytes = std::fs::read(&tmp_path)?;
            let _ = std::fs::remove_file(&tmp_path);
            let _ = normalized_to_physical(0.0, 0.0, &monitor);

            Ok(ScreenCapture {
                width: monitor.width,
                height: monitor.height,
                monitor,
                format: "png".to_string(),
                bytes,
            })
        }
    }

    fn inject_action(&self, action: &InputAction) -> Result<(), OsBridgeError> {
        let monitors = self.monitors()?;
        let cap = detect_wayland_status();
        if cap.is_wayland {
            self.inject_wayland(&monitors, action)
        } else {
            super::inject_with_enigo(&monitors, action)
        }
    }

    fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError> {
        let wayland = detect_wayland_status();
        let mut details = Vec::new();
        let has_display =
            std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();

        if wayland.is_wayland {
            let setup = check_ydotool_udev_setup();
            if !wayland.ydotool_ready {
                details.push(setup.setup_hint);
            }
            if wayland.placement_restricted {
                details.push(format!(
                    "Compositor '{}' restricts arbitrary cursor-anchored window placement; using centered HUD fallback.",
                    wayland.compositor
                ));
            }
            Ok(PermissionStatus {
                accessibility: true,
                screen_recording: has_display,
                input_injection: wayland.ydotool_ready,
                details,
                wayland: Some(wayland),
            })
        } else {
            if !has_display {
                details.push("No X11 DISPLAY detected (headless environment).".to_string());
            }
            Ok(PermissionStatus {
                accessibility: true,
                screen_recording: has_display,
                input_injection: has_display,
                details,
                wayland: Some(wayland),
            })
        }
    }
}

fn parse_xprop_window(output: &str) -> ActiveWindowInfo {
    let mut window_title = String::new();
    let mut app_name = String::from("unknown");
    let mut process_id = None;

    for line in output.lines() {
        if let Some((_, val)) = line.split_once('=') {
            let trimmed = val.trim();
            if line.starts_with("_NET_WM_NAME") || (line.starts_with("WM_NAME") && window_title.is_empty()) {
                window_title = trimmed.trim_matches('"').to_string();
            } else if line.starts_with("WM_CLASS") {
                if let Some(last) = trimmed.split(',').last() {
                    app_name = last.trim().trim_matches('"').to_string();
                }
            } else if line.starts_with("_NET_WM_PID") {
                process_id = trimmed.parse::<u32>().ok();
            }
        }
    }

    ActiveWindowInfo {
        app_name,
        window_title,
        process_id,
        monitor_id: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wayland_capability_detects_missing_ydotool_gracefully() {
        let cap = detect_wayland_status_from_env(
            Some("wayland-0"),
            Some("GNOME"),
            Some("/nonexistent/magic-pointer/ydotool.sock"),
        );
        assert!(cap.is_wayland);
        assert!(!cap.ydotool_ready);
        assert_eq!(cap.compositor, "GNOME");
        assert!(cap.placement_restricted);
    }

    #[test]
    fn test_wayland_capability_x11_and_sway_defaults() {
        let x11 = detect_wayland_status_from_env(None, Some("XFCE"), None);
        assert!(!x11.is_wayland);
        assert!(!x11.placement_restricted);
        assert!(!x11.ydotool_ready);

        let sway = detect_wayland_status_from_env(Some("wayland-1"), Some("sway"), None);
        assert!(sway.is_wayland);
        assert!(!sway.placement_restricted);
        assert_eq!(sway.compositor, "sway");
    }

    #[test]
    fn test_parse_xrandr_and_xprop_helpers() {
        let xrandr_sample = "\
Screen 0: minimum 8 x 8, current 4480 x 1440, maximum 32767 x 32767
eDP-1 connected primary 1920x1080+0+0 (normal left inverted right x axis y axis) 344mm x 194mm
DP-2 connected 2560x1440+1920+0 (normal left inverted right x axis y axis) 597mm x 336mm
HDMI-1 disconnected (normal left inverted right x axis y axis)
";
        let mons = parse_xrandr_monitors(xrandr_sample);
        assert_eq!(mons.len(), 2);
        assert_eq!(mons[0].id, "eDP-1");
        assert_eq!((mons[0].x, mons[0].y, mons[0].width, mons[0].height), (0, 0, 1920, 1080));
        assert_eq!(mons[1].id, "DP-2");
        assert_eq!((mons[1].x, mons[1].y, mons[1].width, mons[1].height), (1920, 0, 2560, 1440));

        let xprop_sample = "\
_NET_WM_NAME(UTF8_STRING) = \"Inbox - Firefox\"
WM_CLASS(STRING) = \"Navigator\", \"firefox\"
_NET_WM_PID(CARDINAL) = 4242
";
        let info = parse_xprop_window(xprop_sample);
        assert_eq!(info.app_name, "firefox");
        assert_eq!(info.window_title, "Inbox - Firefox");
        assert_eq!(info.process_id, Some(4242));
    }

    #[test]
    fn test_linux_check_permissions_never_panics() {
        let bridge = LinuxOsBridge::new();
        let status = bridge.check_permissions();
        assert!(status.is_ok());
    }

    #[test]
    fn test_ydotool_socket_candidates_and_env_forwarding() {
        assert_eq!(
            ydotool_socket_candidates(Some("/custom/ydotool.sock"), Some("/run/user/1000")),
            vec!["/custom/ydotool.sock".to_string()]
        );
        assert_eq!(
            ydotool_socket_candidates(None, Some("/run/user/1000")),
            vec![
                "/tmp/.ydotool_socket".to_string(),
                "/run/ydotoold/socket".to_string(),
                "/run/user/1000/.ydotool_socket".to_string(),
            ]
        );

        let mut cmd = Command::new("ydotool");
        apply_ydotool_socket_env(&mut cmd, Some("/run/ydotoold/socket"));
        let forwarded = cmd
            .get_envs()
            .find(|(k, _)| *k == "YDOTOOL_SOCKET")
            .and_then(|(_, v)| v)
            .and_then(|v| v.to_str());
        assert_eq!(forwarded, Some("/run/ydotoold/socket"));

        let mut cmd_none = Command::new("ydotool");
        apply_ydotool_socket_env(&mut cmd_none, None);
        assert!(cmd_none
            .get_envs()
            .all(|(k, _)| k != "YDOTOOL_SOCKET"));
    }

    #[cfg(unix)]
    #[test]
    fn test_is_usable_ydotool_socket_checks_socket_type_and_listener() {
        let dir = std::env::temp_dir().join(format!("magic-pointer-sock-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let regular_file = dir.join("not_a_socket");
        std::fs::write(&regular_file, b"hello").unwrap();
        assert!(!is_usable_ydotool_socket(&regular_file));

        let sock_path = dir.join("ydotool.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();
        assert!(is_usable_ydotool_socket(&sock_path));
        drop(listener);
        // Parallel tests calling Command::new(...) may briefly hold an O_CLOEXEC copy
        // of the listener fd between fork() and exec(). Wait briefly for release.
        let mut stale_rejected = false;
        for _ in 0..50 {
            if !is_usable_ydotool_socket(&sock_path) {
                stale_rejected = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(sock_path.exists());
        assert!(stale_rejected, "stale Unix socket should not be treated as usable");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_import_crop_geometry_handles_signed_offsets() {
        let primary = MonitorBounds {
            id: "eDP-1".to_string(),
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        assert_eq!(format_import_crop_geometry(&primary), "1920x1080+0+0");

        let right = MonitorBounds {
            id: "DP-1".to_string(),
            x: 1920,
            y: 120,
            width: 2560,
            height: 1440,
            scale_factor: 1.0,
        };
        assert_eq!(format_import_crop_geometry(&right), "2560x1440+1920+120");

        let left_above = MonitorBounds {
            id: "DP-2".to_string(),
            x: -1920,
            y: -240,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        assert_eq!(
            format_import_crop_geometry(&left_above),
            "1920x1080-1920-240"
        );
    }

    #[test]
    fn test_unique_capture_temp_path_increments_counter() {
        let p1 = unique_capture_temp_path("magic-pointer-cap");
        let p2 = unique_capture_temp_path("magic-pointer-cap");
        assert_ne!(p1, p2);
        let pid = std::process::id().to_string();
        assert!(p1.to_string_lossy().contains(&pid));
        assert!(p2.to_string_lossy().contains(&pid));
    }
}
