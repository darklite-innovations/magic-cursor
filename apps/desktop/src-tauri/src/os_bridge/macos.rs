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

/// Parses `(width, height)` from a PNG file's IHDR header.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn parse_png_dimensions(bytes: &[u8]) -> Result<(u32, u32), OsBridgeError> {
    const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 24 || &bytes[0..8] != PNG_SIGNATURE || &bytes[12..16] != b"IHDR" {
        return Err(OsBridgeError::CaptureFailed(
            "invalid PNG data returned by screencapture".to_string(),
        ));
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    if width == 0 || height == 0 {
        return Err(OsBridgeError::CaptureFailed(
            "captured PNG reported zero dimensions".to_string(),
        ));
    }
    Ok((width, height))
}

#[cfg(target_os = "macos")]
mod native {
    use std::ffi::c_void;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::super::resolve_monitor;
    use super::*;

    static CAPTURE_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGGetActiveDisplayList(
            max_displays: u32,
            active_displays: *mut u32,
            display_count: *mut u32,
        ) -> i32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGDisplayCopyDisplayMode(display: u32) -> *const c_void;
        fn CGDisplayModeGetPixelWidth(mode: *const c_void) -> usize;
        fn CGDisplayModeGetWidth(mode: *const c_void) -> usize;
        fn CGDisplayModeRelease(mode: *const c_void);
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

        const MAX_DISPLAYS: usize = 32;
        let mut ids = [0u32; MAX_DISPLAYS];
        let mut count: u32 = 0;
        // SAFETY: `ids` has capacity `MAX_DISPLAYS` and `count` is a valid out-pointer.
        let status = unsafe {
            CGGetActiveDisplayList(MAX_DISPLAYS as u32, ids.as_mut_ptr(), &mut count)
        };
        if status != 0 || count == 0 {
            return Err(OsBridgeError::CaptureFailed(
                "CoreGraphics display enumeration failed".to_string(),
            ));
        }

        let mut monitors = Vec::with_capacity(count as usize);
        for &display_id in &ids[..(count as usize).min(MAX_DISPLAYS)] {
            // SAFETY: `display_id` was returned by `CGGetActiveDisplayList`.
            let bounds = unsafe { CGDisplayBounds(display_id) };
            let scale_factor = unsafe {
                let mode = CGDisplayCopyDisplayMode(display_id);
                if mode.is_null() {
                    1.0
                } else {
                    let logical_w = CGDisplayModeGetWidth(mode);
                    let pixel_w = CGDisplayModeGetPixelWidth(mode);
                    CGDisplayModeRelease(mode);
                    if logical_w > 0 && pixel_w > 0 {
                        pixel_w as f64 / logical_w as f64
                    } else {
                        1.0
                    }
                }
            };
            monitors.push(MonitorBounds {
                id: format!("display-{display_id}"),
                x: bounds.origin.x.round() as i32,
                y: bounds.origin.y.round() as i32,
                width: bounds.size.width.max(0.0).round() as u32,
                height: bounds.size.height.max(0.0).round() as u32,
                scale_factor,
            });
        }
        Ok(monitors)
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
            let monitors = macos_monitors()?;
            let monitor = resolve_monitor(&monitors, monitor_id)?.clone();
            let display_index = monitors
                .iter()
                .position(|m| m.id == monitor.id)
                .unwrap_or(0)
                + 1;

            let seq = CAPTURE_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "magic-pointer-macos-{}-{seq}.png",
                std::process::id()
            ));
            let tmp_str = tmp_path.to_string_lossy().to_string();
            let status = Command::new("screencapture")
                .args(["-x", "-t", "png", "-D", &display_index.to_string(), &tmp_str])
                .status()?;
            if !status.success() {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(OsBridgeError::CaptureFailed(
                    "screencapture failed (check Screen Recording permission)".to_string(),
                ));
            }
            let bytes = std::fs::read(&tmp_path)?;
            let _ = std::fs::remove_file(&tmp_path);
            let (width, height) = parse_png_dimensions(&bytes)?;
            Ok(ScreenCapture {
                monitor,
                width,
                height,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_png_dimensions_valid_and_invalid() {
        let mut png = Vec::with_capacity(24);
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&2560u32.to_be_bytes());
        png.extend_from_slice(&1440u32.to_be_bytes());
        assert_eq!(parse_png_dimensions(&png).unwrap(), (2560, 1440));

        assert!(parse_png_dimensions(&png[..16]).is_err());

        let mut zero_png = png.clone();
        zero_png[16..20].copy_from_slice(&0u32.to_be_bytes());
        assert!(parse_png_dimensions(&zero_png).is_err());

        let mut bad_sig = png;
        bad_sig[0] = b'X';
        assert!(parse_png_dimensions(&bad_sig).is_err());
    }
}
