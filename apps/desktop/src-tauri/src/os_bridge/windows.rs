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

/// Parses Windows PowerShell monitor enumeration output (`id|x|y|w|h|scale` or 5-field `id|x|y|w|h`).
#[cfg(any(target_os = "windows", test))]
pub(crate) fn parse_windows_monitors(output: &str) -> Vec<MonitorBounds> {
    let mut monitors = Vec::new();
    for line in output.lines() {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if parts.len() == 5 || parts.len() == 6 {
            if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (
                parts[1].parse::<i32>(),
                parts[2].parse::<i32>(),
                parts[3].parse::<u32>(),
                parts[4].parse::<u32>(),
            ) {
                let scale_factor = parts
                    .get(5)
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .unwrap_or(1.0);
                monitors.push(MonitorBounds {
                    id: parts[0].to_string(),
                    x,
                    y,
                    width: w,
                    height: h,
                    scale_factor,
                });
            }
        }
    }
    monitors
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

        // PowerShell WinForms fallback with DPI awareness and per-monitor DPI lookup.
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win32Dpi {
    [StructLayout(LayoutKind.Sequential)]
    public struct POINT {
        public int X;
        public int Y;
    }
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr MonitorFromPoint(POINT pt, uint dwFlags);
    [DllImport("shcore.dll")] public static extern int GetDpiForMonitor(IntPtr hmonitor, int dpiType, out uint dpiX, out uint dpiY);
}
"@
[void][Win32Dpi]::SetProcessDPIAware()
[System.Windows.Forms.Screen]::AllScreens | ForEach-Object {
    $b = $_.Bounds
    $scale = 1.0
    try {
        $pt = New-Object Win32Dpi+POINT
        $pt.X = $b.X + [int]($b.Width / 2)
        $pt.Y = $b.Y + [int]($b.Height / 2)
        $hmon = [Win32Dpi]::MonitorFromPoint($pt, 2)
        if ($hmon -ne [IntPtr]::Zero) {
            [uint32]$dpiX = 96
            [uint32]$dpiY = 96
            $hr = [Win32Dpi]::GetDpiForMonitor($hmon, 0, [ref]$dpiX, [ref]$dpiY)
            if ($hr -eq 0 -and $dpiX -gt 0) {
                $scale = $dpiX / 96.0
            }
        }
    } catch {
        $scale = 1.0
    }
    $scaleStr = $scale.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    Write-Output "$($_.DeviceName)|$($b.X)|$($b.Y)|$($b.Width)|$($b.Height)|$scaleStr"
}
"#;
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()?;
        if !out.status.success() {
            return Err(OsBridgeError::CaptureFailed(
                "Windows monitor enumeration failed".to_string(),
            ));
        }
        Ok(parse_windows_monitors(&String::from_utf8_lossy(&out.stdout)))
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
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint procId);
}
"@
$h = [Win32Focus]::GetForegroundWindow()
if ($h -eq [IntPtr]::Zero) {
    exit 0
}
$sb = New-Object System.Text.StringBuilder 512
[void][Win32Focus]::GetWindowText($h, $sb, $sb.Capacity)
[uint32]$procId = 0
[void][Win32Focus]::GetWindowThreadProcessId($h, [ref]$procId)
$procName = ""
if ($procId -ne 0) {
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($null -ne $proc) {
        $procName = $proc.ProcessName
    }
}
Write-Output "$procName|$procId|$($sb.ToString())"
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
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Err(OsBridgeError::CaptureFailed(
                "no active foreground window".to_string(),
            ));
        }
        let parts: Vec<&str> = trimmed.splitn(3, '|').collect();
        if parts.len() == 3 {
            let process_id = parts[1].parse::<u32>().ok().filter(|&p| p != 0);
            Ok(ActiveWindowInfo {
                app_name: parts[0].to_string(),
                process_id,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_windows_monitors_with_and_without_scale() {
        let sample = "\
\\\\.\\DISPLAY1|0|0|3840|2160|1.5
\\\\.\\DISPLAY2|3840|0|1920|1080|bad_scale
\\\\.\\DISPLAY3|-1920|0|1920|1080
";
        let mons = parse_windows_monitors(sample);
        assert_eq!(mons.len(), 3);
        assert_eq!(mons[0].id, r"\\.\DISPLAY1");
        assert_eq!((mons[0].width, mons[0].height), (3840, 2160));
        assert!((mons[0].scale_factor - 1.5).abs() < 1e-6);
        assert!((mons[1].scale_factor - 1.0).abs() < 1e-6);
        assert_eq!(mons[2].x, -1920);
        assert!((mons[2].scale_factor - 1.0).abs() < 1e-6);
    }
}
