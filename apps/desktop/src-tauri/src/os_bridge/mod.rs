pub mod coords;
pub mod linux;
pub mod macos;
pub mod windows;

use std::fmt;

use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use serde::{Deserialize, Serialize};

pub use coords::{normalized_to_physical, physical_to_normalized, MonitorBounds, NormalizedPoint};
pub use linux::WaylandCapability;

/// Metadata about the currently focused OS window, used by daemon exclusion rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveWindowInfo {
    pub app_name: String,
    pub window_title: String,
    pub process_id: Option<u32>,
    pub monitor_id: Option<String>,
}

/// Captured monitor frame encoded in a portable image/raw format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenCapture {
    pub monitor: MonitorBounds,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub bytes: Vec<u8>,
}

/// Desktop input actions supported by `OsBridge::inject_action`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action_type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum InputAction {
    Move {
        target: NormalizedPoint,
    },
    Click {
        target: NormalizedPoint,
    },
    DoubleClick {
        target: NormalizedPoint,
    },
    RightClick {
        target: NormalizedPoint,
    },
    Drag {
        from: NormalizedPoint,
        to: NormalizedPoint,
    },
    Scroll {
        target: Option<NormalizedPoint>,
        delta_x: i32,
        delta_y: i32,
    },
    Type {
        text: String,
    },
    Hotkey {
        keys: Vec<String>,
    },
}

/// Cross-platform OS permission and capability report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionStatus {
    pub accessibility: bool,
    pub screen_recording: bool,
    pub input_injection: bool,
    pub details: Vec<String>,
    pub wayland: Option<WaylandCapability>,
}

/// Errors produced by `OsBridge` operations.
#[derive(Debug)]
pub enum OsBridgeError {
    Unsupported(String),
    PermissionDenied(String),
    MonitorNotFound(String),
    CaptureFailed(String),
    InjectionFailed(String),
    Io(std::io::Error),
}

impl fmt::Display for OsBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "unsupported OS operation: {msg}"),
            Self::PermissionDenied(msg) => write!(f, "permission denied: {msg}"),
            Self::MonitorNotFound(msg) => write!(f, "monitor not found: {msg}"),
            Self::CaptureFailed(msg) => write!(f, "screen capture failed: {msg}"),
            Self::InjectionFailed(msg) => write!(f, "input injection failed: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for OsBridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for OsBridgeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Cross-platform abstraction for window inspection, screen capture, input injection, and permissions.
pub trait OsBridge: Send + Sync {
    fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError>;
    fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError>;
    fn capture_monitor(&self, monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError>;
    fn inject_action(&self, action: &InputAction) -> Result<(), OsBridgeError>;
    fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError>;
}

/// Constructs the active platform's `OsBridge` implementation.
pub fn create_os_bridge() -> Box<dyn OsBridge> {
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxOsBridge::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacOsBridge::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsOsBridge::new())
    }
}

/// Resolves a monitor by `monitor_id`, defaulting to the primary/first monitor if `None`.
pub(crate) fn resolve_monitor<'a>(
    monitors: &'a [MonitorBounds],
    monitor_id: Option<&str>,
) -> Result<&'a MonitorBounds, OsBridgeError> {
    if monitors.is_empty() {
        return Err(OsBridgeError::MonitorNotFound(
            "no active monitors detected".to_string(),
        ));
    }
    match monitor_id {
        Some(id) if !id.is_empty() => monitors
            .iter()
            .find(|m| m.id == id)
            .ok_or_else(|| OsBridgeError::MonitorNotFound(id.to_string())),
        _ => Ok(&monitors[0]),
    }
}

/// Resolves a `NormalizedPoint` into physical coordinates using the available monitors.
pub(crate) fn resolve_point(
    monitors: &[MonitorBounds],
    point: &NormalizedPoint,
) -> Result<(i32, i32), OsBridgeError> {
    let monitor = resolve_monitor(monitors, Some(&point.monitor_id))?;
    Ok(normalized_to_physical(point.x, point.y, monitor))
}

/// Parses a human-readable key token (e.g. `"ctrl"`, `"enter"`, `"a"`) into an `enigo::Key`.
pub(crate) fn parse_enigo_key(name: &str) -> Result<Key, OsBridgeError> {
    let trimmed = name.trim();
    let lower = trimmed.to_ascii_lowercase();
    let key = match lower.as_str() {
        "ctrl" | "control" => Key::Control,
        "alt" | "option" => Key::Alt,
        "shift" => Key::Shift,
        "super" | "meta" | "cmd" | "command" | "win" => Key::Meta,
        "enter" | "return" => Key::Return,
        "esc" | "escape" => Key::Escape,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "backspace" => Key::Backspace,
        "delete" | "del" => Key::Delete,
        "capslock" => Key::CapsLock,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" | "page_up" => Key::PageUp,
        "pagedown" | "page_down" => Key::PageDown,
        "up" | "uparrow" => Key::UpArrow,
        "down" | "downarrow" => Key::DownArrow,
        "left" | "leftarrow" => Key::LeftArrow,
        "right" | "rightarrow" => Key::RightArrow,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        _ => {
            let mut chars = trimmed.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Key::Unicode(c),
                _ => {
                    return Err(OsBridgeError::InjectionFailed(format!(
                        "unrecognized key token: {name}"
                    )))
                }
            }
        }
    };
    Ok(key)
}

/// Executes a hotkey chord, releasing every pressed modifier in reverse order
/// even if a subsequent modifier press or the final key click fails.
pub(crate) fn execute_hotkey_sequence(
    keys: &[Key],
    mut send: impl FnMut(Key, Direction) -> Result<(), OsBridgeError>,
) -> Result<(), OsBridgeError> {
    let Some((last, modifiers)) = keys.split_last() else {
        return Ok(());
    };

    let mut pressed = Vec::with_capacity(modifiers.len());
    let mut result = Ok(());

    for &modifier in modifiers {
        match send(modifier, Direction::Press) {
            Ok(()) => pressed.push(modifier),
            Err(err) => {
                result = Err(err);
                break;
            }
        }
    }

    if result.is_ok() {
        result = send(*last, Direction::Click);
    }

    for modifier in pressed.into_iter().rev() {
        let _ = send(modifier, Direction::Release);
    }

    result
}

/// Shared `enigo` action dispatcher used by X11 Linux, macOS, and Windows backends.
pub(crate) fn inject_with_enigo(
    monitors: &[MonitorBounds],
    action: &InputAction,
) -> Result<(), OsBridgeError> {
    let mut enigo = Enigo::new(&Settings::default())
        .map_err(|e| OsBridgeError::InjectionFailed(format!("failed to initialize enigo: {e}")))?;

    let map_err = |e: enigo::InputError| OsBridgeError::InjectionFailed(e.to_string());

    match action {
        InputAction::Move { target } => {
            let (px, py) = resolve_point(monitors, target)?;
            enigo.move_mouse(px, py, Coordinate::Abs).map_err(map_err)?;
        }
        InputAction::Click { target } => {
            let (px, py) = resolve_point(monitors, target)?;
            enigo.move_mouse(px, py, Coordinate::Abs).map_err(map_err)?;
            enigo.button(Button::Left, Direction::Click).map_err(map_err)?;
        }
        InputAction::DoubleClick { target } => {
            let (px, py) = resolve_point(monitors, target)?;
            enigo.move_mouse(px, py, Coordinate::Abs).map_err(map_err)?;
            enigo.button(Button::Left, Direction::Click).map_err(map_err)?;
            enigo.button(Button::Left, Direction::Click).map_err(map_err)?;
        }
        InputAction::RightClick { target } => {
            let (px, py) = resolve_point(monitors, target)?;
            enigo.move_mouse(px, py, Coordinate::Abs).map_err(map_err)?;
            enigo.button(Button::Right, Direction::Click).map_err(map_err)?;
        }
        InputAction::Drag { from, to } => {
            let (fx, fy) = resolve_point(monitors, from)?;
            let (tx, ty) = resolve_point(monitors, to)?;
            enigo.move_mouse(fx, fy, Coordinate::Abs).map_err(map_err)?;
            enigo.button(Button::Left, Direction::Press).map_err(map_err)?;
            enigo.move_mouse(tx, ty, Coordinate::Abs).map_err(map_err)?;
            enigo.button(Button::Left, Direction::Release).map_err(map_err)?;
        }
        InputAction::Scroll {
            target,
            delta_x,
            delta_y,
        } => {
            if let Some(point) = target {
                let (px, py) = resolve_point(monitors, point)?;
                enigo.move_mouse(px, py, Coordinate::Abs).map_err(map_err)?;
            }
            if *delta_y != 0 {
                enigo.scroll(*delta_y, Axis::Vertical).map_err(map_err)?;
            }
            if *delta_x != 0 {
                enigo.scroll(*delta_x, Axis::Horizontal).map_err(map_err)?;
            }
        }
        InputAction::Type { text } => {
            enigo.text(text).map_err(map_err)?;
        }
        InputAction::Hotkey { keys } => {
            if keys.is_empty() {
                return Ok(());
            }
            let parsed: Vec<Key> = keys
                .iter()
                .map(|k| parse_enigo_key(k))
                .collect::<Result<_, _>>()?;
            execute_hotkey_sequence(&parsed, |key, dir| enigo.key(key, dir).map_err(map_err))?;
        }
    }

    Ok(())
}

#[cfg(feature = "native-capture")]
pub(crate) fn capture_with_xcap(monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
    let xcap_monitors = xcap::Monitor::all()
        .map_err(|e| OsBridgeError::CaptureFailed(format!("xcap monitor enumeration failed: {e}")))?;

    let mut bounds_list = Vec::with_capacity(xcap_monitors.len());
    for (idx, m) in xcap_monitors.iter().enumerate() {
        let name = m.name().unwrap_or_else(|_| format!("display-{idx}"));
        bounds_list.push(MonitorBounds {
            id: name,
            x: m.x().unwrap_or(0),
            y: m.y().unwrap_or(0),
            width: m.width().unwrap_or(0),
            height: m.height().unwrap_or(0),
            scale_factor: f64::from(m.scale_factor().unwrap_or(1.0)),
        });
    }

    let selected = resolve_monitor(&bounds_list, monitor_id)?;
    let selected_idx = bounds_list
        .iter()
        .position(|b| b.id == selected.id)
        .unwrap_or(0);
    let target_monitor = &xcap_monitors[selected_idx];

    let image = target_monitor
        .capture_image()
        .map_err(|e| OsBridgeError::CaptureFailed(format!("xcap capture_image failed: {e}")))?;
    let width = image.width();
    let height = image.height();
    let bytes = image.into_raw();

    Ok(ScreenCapture {
        monitor: selected.clone(),
        width,
        height,
        format: "rgba8".to_string(),
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_enigo_key_mappings() {
        assert_eq!(parse_enigo_key("Ctrl").unwrap(), Key::Control);
        assert_eq!(parse_enigo_key("enter").unwrap(), Key::Return);
        assert_eq!(parse_enigo_key("Esc").unwrap(), Key::Escape);
        assert_eq!(parse_enigo_key("c").unwrap(), Key::Unicode('c'));
        assert!(parse_enigo_key("unknown_multichar_key").is_err());
    }

    #[test]
    fn test_resolve_monitor_and_point_clamping() {
        let monitors = vec![
            MonitorBounds {
                id: "primary".to_string(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_factor: 1.0,
            },
            MonitorBounds {
                id: "DP-2".to_string(),
                x: 1920,
                y: 0,
                width: 2560,
                height: 1440,
                scale_factor: 1.5,
            },
        ];

        let pt = NormalizedPoint {
            x: 0.5,
            y: 0.5,
            monitor_id: "DP-2".to_string(),
        };
        assert_eq!(resolve_point(&monitors, &pt).unwrap(), (3200, 720));

        let clamped_pt = NormalizedPoint {
            x: -0.5,
            y: 2.0,
            monitor_id: "primary".to_string(),
        };
        assert_eq!(resolve_point(&monitors, &clamped_pt).unwrap(), (0, 1079));

        // Unknown monitor must return MonitorNotFound rather than silently clicking primary.
        let missing_pt = NormalizedPoint {
            x: 0.5,
            y: 0.5,
            monitor_id: "missing".to_string(),
        };
        let err = resolve_point(&monitors, &missing_pt).unwrap_err();
        assert!(matches!(err, OsBridgeError::MonitorNotFound(ref id) if id == "missing"));
    }

    #[test]
    fn test_execute_hotkey_sequence_releases_pressed_modifiers_on_partial_failure() {
        let mut events = Vec::new();
        let keys = [Key::Control, Key::Shift, Key::Unicode('c')];

        // Fail on the second modifier press (Shift).
        let res = execute_hotkey_sequence(&keys, |k, dir| {
            events.push((k, dir));
            if k == Key::Shift && dir == Direction::Press {
                return Err(OsBridgeError::InjectionFailed("shift failed".to_string()));
            }
            Ok(())
        });
        assert!(res.is_err());
        assert_eq!(
            events,
            vec![
                (Key::Control, Direction::Press),
                (Key::Shift, Direction::Press),
                (Key::Control, Direction::Release),
            ]
        );

        // Fail on the main key click; all modifiers release in reverse order.
        events.clear();
        let res = execute_hotkey_sequence(&keys, |k, dir| {
            events.push((k, dir));
            if k == Key::Unicode('c') && dir == Direction::Click {
                return Err(OsBridgeError::InjectionFailed("key failed".to_string()));
            }
            Ok(())
        });
        assert!(res.is_err());
        assert_eq!(
            events,
            vec![
                (Key::Control, Direction::Press),
                (Key::Shift, Direction::Press),
                (Key::Unicode('c'), Direction::Click),
                (Key::Shift, Direction::Release),
                (Key::Control, Direction::Release),
            ]
        );

        // Happy path: press modifiers, click main key, release modifiers in reverse order.
        events.clear();
        execute_hotkey_sequence(&keys, |k, dir| {
            events.push((k, dir));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            events,
            vec![
                (Key::Control, Direction::Press),
                (Key::Shift, Direction::Press),
                (Key::Unicode('c'), Direction::Click),
                (Key::Shift, Direction::Release),
                (Key::Control, Direction::Release),
            ]
        );
    }
}
