use super::{
    ActiveWindowInfo, InputAction, MonitorBounds, OsBridge, OsBridgeError, PermissionStatus,
    ScreenCapture,
};

/// macOS OS bridge using CoreGraphics/Accessibility checks, `enigo`, and `xcap`/`screencapture`.
#[derive(Debug, Default)]
pub struct MacOsBridge;

impl MacOsBridge {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(target_os = "macos")]
mod native {
    use std::process::Command;

    use super::*;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
    }

    pub fn check_macos_permissions() -> PermissionStatus {
        // SAFETY: Both functions are thread-safe Apple framework C entrypoints with no pointer args.
        let accessibility = unsafe { AXIsProcessTrusted() };
        let screen_recording = unsafe { CGPreflightScreenCaptureAccess() };
        let mut details = Vec::new();
        if !accessibility {
            details.push(
                "Enable Accessibility permission in System Settings -> Privacy & Security -> Accessibility."
                    .to_string(),
            );
        }
        if !screen_recording {
            details.push(
                "Enable Screen Recording permission in System Settings -> Privacy & Security -> Screen Recording."
                    .to_string(),
            );
        }
        PermissionStatus {
            accessibility,
            screen_recording,
            input_injection: accessibility,
            details,
            wayland: None,
        }
    }

    pub fn macos_active_window() -> Result<ActiveWindowInfo, OsBridgeError> {
        let script = r#"
tell application "System Events"
    set frontApp to first application process whose frontmost is true
    set appName to name of frontApp
    set winTitle to ""
    try
        set winTitle to name of front window of frontApp
    end try
    return appName & "\n" & winTitle
end tell
"#;
        let out = Command::new("osascript").args(["-e", script]).output()?;
        if !out.status.success() {
            return Err(OsBridgeError::PermissionDenied(
                "macOS active window query requires Accessibility/Automation permission"
                    .to_string(),
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut lines = stdout.lines();
        let app_name = lines.next().unwrap_or("unknown").trim().to_string();
        let window_title = lines.next().unwrap_or("").trim().to_string();
        Ok(ActiveWindowInfo {
            app_name,
            window_title,
            process_id: None,
            monitor_id: None,
        })
    }

    pub fn macos_monitors() -> Result<Vec<MonitorBounds>, OsBridgeError> {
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
        Err(OsBridgeError::CaptureFailed(
            "macOS monitor enumeration requires the `native-capture` feature".to_string(),
        ))
    }

    pub fn macos_capture_monitor(
        monitor_id: Option<&str>,
    ) -> Result<ScreenCapture, OsBridgeError> {
        #[cfg(feature = "native-capture")]
        {
            return super::super::capture_with_xcap(monitor_id);
        }

        #[cfg(not(feature = "native-capture"))]
        {
            let _ = monitor_id;
            let tmp_path = std::env::temp_dir().join(format!(
                "magic-pointer-macos-{}.png",
                std::process::id()
            ));
            let tmp_str = tmp_path.to_string_lossy().to_string();
            let status = Command::new("screencapture")
                .args(["-x", "-t", "png", &tmp_str])
                .status()?;
            if !status.success() {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(OsBridgeError::CaptureFailed(
                    "screencapture failed (check Screen Recording permission)".to_string(),
                ));
            }
            let bytes = std::fs::read(&tmp_path)?;
            let _ = std::fs::remove_file(&tmp_path);
            Ok(ScreenCapture {
                monitor: MonitorBounds {
                    id: "main".to_string(),
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                    scale_factor: 1.0,
                },
                width: 0,
                height: 0,
                format: "png".to_string(),
                bytes,
            })
        }
    }
}

impl OsBridge for MacOsBridge {
    fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError> {
        #[cfg(target_os = "macos")]
        {
            return native::macos_monitors();
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(OsBridgeError::Unsupported(
                "MacOsBridge is only available on macOS".to_string(),
            ))
        }
    }

    fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError> {
        #[cfg(target_os = "macos")]
        {
            return native::macos_active_window();
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(OsBridgeError::Unsupported(
                "MacOsBridge is only available on macOS".to_string(),
            ))
        }
    }

    fn capture_monitor(&self, monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
        #[cfg(target_os = "macos")]
        {
            return native::macos_capture_monitor(monitor_id);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = monitor_id;
            Err(OsBridgeError::Unsupported(
                "MacOsBridge is only available on macOS".to_string(),
            ))
        }
    }

    fn inject_action(&self, action: &InputAction) -> Result<(), OsBridgeError> {
        #[cfg(target_os = "macos")]
        {
            let perms = native::check_macos_permissions();
            if !perms.accessibility {
                return Err(OsBridgeError::PermissionDenied(perms.details.join(" ")));
            }
            let monitors = self.monitors()?;
            return super::inject_with_enigo(&monitors, action);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = action;
            Err(OsBridgeError::Unsupported(
                "MacOsBridge is only available on macOS".to_string(),
            ))
        }
    }

    fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError> {
        #[cfg(target_os = "macos")]
        {
            return Ok(native::check_macos_permissions());
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(OsBridgeError::Unsupported(
                "MacOsBridge is only available on macOS".to_string(),
            ))
        }
    }
}
