use super::{
    ActiveWindowInfo, InputAction, MonitorBounds, OsBridge, OsBridgeError, PermissionStatus,
    ScreenCapture,
};

/// Windows OS bridge supporting DPI-aware monitor bounds, `enigo` SendInput, and `xcap` capture.
#[derive(Debug, Default)]
pub struct WindowsOsBridge;

impl WindowsOsBridge {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(target_os = "windows")]
mod native {
    use std::process::Command;

    use super::*;

    pub fn windows_monitors() -> Result<Vec<MonitorBounds>, OsBridgeError> {
        #[cfg(feature = "native-capture")]
        {
            if let Ok(xcap_mons) = xcap::Monitor::all() {
                if !xcap_mons.is_empty() {
                    return Ok(xcap_mons
                        .into_iter()
                        .enumerate()
                        .map(|(idx, m)| MonitorBounds {
                            id: m.name().unwrap_or_else(|_| format!("DISPLAY{}", idx + 1)),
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

        // PowerShell WinForms fallback with DPI awareness
        let script = "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Screen]::AllScreens | ForEach-Object { \"$($_.DeviceName)|$($_.Bounds.X)|$($_.Bounds.Y)|$($_.Bounds.Width)|$($_.Bounds.Height)\" }";
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()?;
        if !out.status.success() {
            return Err(OsBridgeError::CaptureFailed(
                "Windows monitor enumeration failed".to_string(),
            ));
        }
        let mut monitors = Vec::new();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let parts: Vec<&str> = line.trim().split('|').collect();
            if parts.len() == 5 {
                if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (
                    parts[1].parse::<i32>(),
                    parts[2].parse::<i32>(),
                    parts[3].parse::<u32>(),
                    parts[4].parse::<u32>(),
                ) {
                    monitors.push(MonitorBounds {
                        id: parts[0].to_string(),
                        x,
                        y,
                        width: w,
                        height: h,
                        scale_factor: 1.0,
                    });
                }
            }
        }
        Ok(monitors)
    }

    pub fn windows_active_window() -> Result<ActiveWindowInfo, OsBridgeError> {
        let script = r#"
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public class Win32Focus {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr hWnd, StringBuilder text, int count);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
}
"@
$h = [Win32Focus]::GetForegroundWindow()
$sb = New-Object System.Text.StringBuilder 512
[void][Win32Focus]::GetWindowText($h, $sb, $sb.Capacity)
[uint32]$pid = 0
[void][Win32Focus]::GetWindowThreadProcessId($h, [ref]$pid)
$proc = Get-Process -Id $pid -ErrorAction SilentlyContinue
Write-Output "$($proc.ProcessName)|$pid|$($sb.ToString())"
"#;
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()?;
        if !out.status.success() {
            return Err(OsBridgeError::CaptureFailed(
                "Windows foreground window query failed".to_string(),
            ));
        }
        let line = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = line.trim().splitn(3, '|').collect();
        if parts.len() == 3 {
            Ok(ActiveWindowInfo {
                app_name: parts[0].to_string(),
                process_id: parts[1].parse::<u32>().ok(),
                window_title: parts[2].to_string(),
                monitor_id: None,
            })
        } else {
            Err(OsBridgeError::CaptureFailed(
                "unexpected Windows foreground output".to_string(),
            ))
        }
    }
}

impl OsBridge for WindowsOsBridge {
    fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError> {
        #[cfg(target_os = "windows")]
        {
            return native::windows_monitors();
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(OsBridgeError::Unsupported(
                "WindowsOsBridge is only available on Windows".to_string(),
            ))
        }
    }

    fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError> {
        #[cfg(target_os = "windows")]
        {
            return native::windows_active_window();
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(OsBridgeError::Unsupported(
                "WindowsOsBridge is only available on Windows".to_string(),
            ))
        }
    }

    fn capture_monitor(&self, monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
        #[cfg(all(target_os = "windows", feature = "native-capture"))]
        {
            return super::capture_with_xcap(monitor_id);
        }
        #[cfg(not(all(target_os = "windows", feature = "native-capture")))]
        {
            let _ = monitor_id;
            Err(OsBridgeError::Unsupported(
                "Windows screen capture requires `native-capture` on Windows".to_string(),
            ))
        }
    }

    fn inject_action(&self, action: &InputAction) -> Result<(), OsBridgeError> {
        #[cfg(target_os = "windows")]
        {
            let monitors = self.monitors()?;
            return super::inject_with_enigo(&monitors, action);
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = action;
            Err(OsBridgeError::Unsupported(
                "WindowsOsBridge is only available on Windows".to_string(),
            ))
        }
    }

    fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError> {
        #[cfg(target_os = "windows")]
        {
            Ok(PermissionStatus {
                accessibility: true,
                screen_recording: true,
                input_injection: true,
                details: vec![
                    "Note: targeting elevated (Administrator) windows requires matching UIPI privilege."
                        .to_string(),
                ],
                wayland: None,
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(OsBridgeError::Unsupported(
                "WindowsOsBridge is only available on Windows".to_string(),
            ))
        }
    }
}
