pub mod daemon_manager;
pub mod os_bridge;
pub mod panic;
pub mod wiggle;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

pub use daemon_manager::{DaemonInfo, DaemonLaunchConfig, DaemonManager};
pub use os_bridge::{
    normalized_to_physical, physical_to_normalized, ActiveWindowInfo, InputAction, MonitorBounds,
    OsBridge, WaylandCapability,
};
pub use panic::PanicController;
pub use wiggle::{WiggleConfig, WiggleDetector};

pub const DEFAULT_OVERLAY_WIDTH: u32 = 520;
pub const DEFAULT_OVERLAY_HEIGHT: u32 = 420;
pub const CURSOR_OFFSET_X: i32 = 24;
pub const CURSOR_OFFSET_Y: i32 = 24;
pub const SUMMON_EVENT_NAME: &str = "magic-pointer://summon";

/// Event payload emitted to the overlay frontend when wiggle or global hotkey summons it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummonEventPayload {
    pub cursor_x: f64,
    pub cursor_y: f64,
    pub monitor_id: String,
    pub source: String,
}

/// Computed physical screen placement for the overlay window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayPosition {
    pub x: i32,
    pub y: i32,
    pub mode: String,
}

/// Payload returned by the `summon_overlay` command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummonOverlayResult {
    pub position: OverlayPosition,
    pub click_through: bool,
    pub placement_restricted: bool,
}

/// Base64-encoded monitor screenshot returned by the `capture_monitor` command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorCaptureResult {
    pub monitor: MonitorBounds,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub data_b64: String,
}

/// Encodes raw bytes as standard RFC 4648 base64 without extra crate dependencies.
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Pure helper returning active window metadata via `OsBridge`.
pub fn get_active_window_info(state: &AppState) -> Result<ActiveWindowInfo, String> {
    state.os_bridge.active_window().map_err(|e| e.to_string())
}

/// Pure helper delegating an `InputAction` to `OsBridge::inject_action`.
pub fn execute_input_action(bridge: &dyn OsBridge, action: &InputAction) -> Result<(), String> {
    bridge.inject_action(action).map_err(|e| e.to_string())
}

/// Builds a normalized `SummonEventPayload` from physical cursor coordinates.
pub fn build_summon_event_payload(
    cursor_px: (i32, i32),
    monitors: &[MonitorBounds],
    source: &str,
) -> SummonEventPayload {
    let fallback = default_fallback_monitor();
    let monitor = monitors
        .iter()
        .find(|m| m.contains_physical(cursor_px.0, cursor_px.1))
        .or_else(|| monitors.first())
        .unwrap_or(&fallback);
    let (nx, ny) = physical_to_normalized(cursor_px.0, cursor_px.1, monitor);
    SummonEventPayload {
        cursor_x: nx,
        cursor_y: ny,
        monitor_id: monitor.id.clone(),
        source: source.to_string(),
    }
}

/// Pure helper capturing a monitor screenshot and encoding it as base64.
pub fn capture_monitor_payload(
    state: &AppState,
    monitor_id: Option<&str>,
) -> Result<MonitorCaptureResult, String> {
    let capture = state
        .os_bridge
        .capture_monitor(monitor_id)
        .map_err(|e| e.to_string())?;
    Ok(MonitorCaptureResult {
        monitor: capture.monitor,
        width: capture.width,
        height: capture.height,
        format: capture.format,
        data_b64: encode_base64(&capture.bytes),
    })
}

/// Shared application state managed across Tauri commands and global hooks.
pub struct AppState {
    pub panic_controller: Arc<PanicController>,
    pub daemon_manager: Arc<DaemonManager>,
    pub wiggle_detector: Mutex<WiggleDetector>,
    pub os_bridge: Box<dyn OsBridge>,
    pub click_through: Arc<AtomicBool>,
    pub wayland: Option<WaylandCapability>,
}

impl AppState {
    pub fn new(
        daemon_manager: Arc<DaemonManager>,
        os_bridge: Box<dyn OsBridge>,
        wayland: Option<WaylandCapability>,
    ) -> Self {
        let info = daemon_manager.info();
        let panic_controller = Arc::new(PanicController::new());
        panic_controller.set_daemon_target(info.port, info.token);

        Self {
            panic_controller,
            daemon_manager,
            wiggle_detector: Mutex::new(WiggleDetector::default()),
            os_bridge,
            click_through: Arc::new(AtomicBool::new(true)), // strict idle click-through
            wayland,
        }
    }

    pub fn is_click_through(&self) -> bool {
        self.click_through.load(Ordering::Acquire)
    }

    pub fn set_click_through_flag(&self, ignore: bool) -> bool {
        self.click_through.store(ignore, Ordering::SeqCst);
        ignore
    }
}

/// Computes overlay physical placement near the cursor, or falls back to
/// centered fixed HUD coordinates when Wayland restricts client placement.
pub fn compute_overlay_position(
    cursor_px: (i32, i32),
    monitor: &MonitorBounds,
    overlay_width: u32,
    overlay_height: u32,
    wayland: Option<&WaylandCapability>,
) -> OverlayPosition {
    let max_dx = monitor.width.saturating_sub(overlay_width) as i32;
    let max_dy = monitor.height.saturating_sub(overlay_height) as i32;

    if wayland.map(|w| w.placement_restricted).unwrap_or(false) {
        return OverlayPosition {
            x: monitor.x.saturating_add(max_dx / 2),
            y: monitor.y.saturating_add(max_dy / 2),
            mode: "centered_fallback".to_string(),
        };
    }

    let min_x = monitor.x;
    let min_y = monitor.y;
    let max_x = monitor.x.saturating_add(max_dx);
    let max_y = monitor.y.saturating_add(max_dy);

    let target_x = cursor_px.0.saturating_add(CURSOR_OFFSET_X).clamp(min_x, max_x);
    let target_y = cursor_px.1.saturating_add(CURSOR_OFFSET_Y).clamp(min_y, max_y);

    OverlayPosition {
        x: target_x,
        y: target_y,
        mode: "cursor_anchored".to_string(),
    }
}

fn default_fallback_monitor() -> MonitorBounds {
    MonitorBounds {
        id: "primary".to_string(),
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
        scale_factor: 1.0,
    }
}

/// Updates state when summoning the overlay (disables idle click-through and
/// resolves cursor-anchored or centered Wayland-fallback placement).
pub fn resolve_summon_state(
    state: &AppState,
    cursor_x: Option<f64>,
    cursor_y: Option<f64>,
    monitor_id: Option<&str>,
) -> SummonOverlayResult {
    state.panic_controller.reset();
    state.set_click_through_flag(false);

    let monitors = state.os_bridge.monitors().unwrap_or_default();
    let fallback = default_fallback_monitor();
    let monitor = match monitor_id {
        Some(id) if !id.is_empty() => monitors.iter().find(|m| m.id == id),
        _ => None,
    }
    .or_else(|| monitors.first())
    .unwrap_or(&fallback);

    let nx = cursor_x.unwrap_or(0.5);
    let ny = cursor_y.unwrap_or(0.5);
    let cursor_px = normalized_to_physical(nx, ny, monitor);
    let placement_restricted = state
        .wayland
        .as_ref()
        .map(|w| w.placement_restricted)
        .unwrap_or(false);

    let position = compute_overlay_position(
        cursor_px,
        monitor,
        DEFAULT_OVERLAY_WIDTH,
        DEFAULT_OVERLAY_HEIGHT,
        state.wayland.as_ref(),
    );

    SummonOverlayResult {
        position,
        click_through: false,
        placement_restricted,
    }
}

/// Aborts execution via `DaemonManager`/`PanicController` and restores idle click-through.
pub fn abort_execution_state(state: &AppState) -> bool {
    state.daemon_manager.abort(&state.panic_controller);
    state.set_click_through_flag(true);
    state.panic_controller.is_aborted()
}

#[cfg(feature = "tauri-app")]
mod tauri_app {
    use super::*;
    use tauri::Manager;

    #[tauri::command]
    fn summon_overlay(
        window: tauri::WebviewWindow,
        state: tauri::State<'_, AppState>,
        cursor_x: Option<f64>,
        cursor_y: Option<f64>,
        monitor_id: Option<String>,
    ) -> Result<SummonOverlayResult, String> {
        window
            .set_ignore_cursor_events(false)
            .map_err(|e| format!("failed to disable click-through: {e}"))?;

        let result = resolve_summon_state(
            &state,
            cursor_x,
            cursor_y,
            monitor_id.as_deref(),
        );

        if result.placement_restricted {
            let _ = window.center();
        } else {
            let _ = window.set_position(tauri::PhysicalPosition::new(
                result.position.x,
                result.position.y,
            ));
        }
        let _ = window.show();
        let _ = window.set_focus();

        Ok(result)
    }

    #[tauri::command]
    fn set_click_through(
        window: tauri::WebviewWindow,
        state: tauri::State<'_, AppState>,
        ignore: bool,
    ) -> Result<bool, String> {
        window
            .set_ignore_cursor_events(ignore)
            .map_err(|e| format!("failed to set click-through={ignore}: {e}"))?;
        state.set_click_through_flag(ignore);
        Ok(ignore)
    }

    #[tauri::command]
    fn get_daemon_info(state: tauri::State<'_, AppState>) -> Result<DaemonInfo, String> {
        Ok(state.daemon_manager.info())
    }

    #[tauri::command]
    fn get_active_window(state: tauri::State<'_, AppState>) -> Result<ActiveWindowInfo, String> {
        get_active_window_info(&state)
    }

    #[tauri::command]
    fn capture_monitor(
        state: tauri::State<'_, AppState>,
        monitor_id: Option<String>,
    ) -> Result<MonitorCaptureResult, String> {
        capture_monitor_payload(&state, monitor_id.as_deref())
    }

    #[tauri::command]
    fn abort_execution(
        window: tauri::WebviewWindow,
        state: tauri::State<'_, AppState>,
    ) -> Result<bool, String> {
        let aborted = abort_execution_state(&state);
        let _ = window.set_ignore_cursor_events(true);
        Ok(aborted)
    }

    #[tauri::command]
    fn inject_action(
        state: tauri::State<'_, AppState>,
        action: InputAction,
    ) -> Result<(), String> {
        if state.panic_controller.is_aborted() {
            return Err("execution aborted".to_string());
        }
        execute_input_action(state.os_bridge.as_ref(), &action)
    }

    pub fn emit_summon_event(app: &tauri::AppHandle, payload: SummonEventPayload) {
        use tauri::Emitter;
        if let Some(state) = app.try_state::<AppState>() {
            state.panic_controller.reset();
            state.set_click_through_flag(false);
        }
        if let Some(window) = app.get_webview_window("overlay") {
            let _ = window.set_ignore_cursor_events(false);
            let _ = window.show();
            let _ = window.set_focus();
        }
        let _ = app.emit(SUMMON_EVENT_NAME, payload);
    }

    #[cfg(feature = "global-hook")]
    fn start_wiggle_summon_hook(app: tauri::AppHandle) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let callback = move |event: rdev::Event| {
                if let rdev::EventType::MouseMove { x, y } = event.event_type {
                    if let Some(state) = app.try_state::<AppState>() {
                        let triggered = state
                            .wiggle_detector
                            .lock()
                            .map(|mut d| d.record_now(x, y))
                            .unwrap_or(false);
                        if triggered {
                            let monitors = state.os_bridge.monitors().unwrap_or_default();
                            let payload = build_summon_event_payload(
                                (x.round() as i32, y.round() as i32),
                                &monitors,
                                "wiggle",
                            );
                            emit_summon_event(&app, payload);
                        }
                    }
                }
            };
            if let Err(err) = rdev::listen(callback) {
                eprintln!("magic-pointer: global wiggle hook exited with error: {err:?}");
            }
        })
    }

    pub fn run() {
        let bridge = os_bridge::create_os_bridge();
        let wayland = bridge.check_permissions().ok().and_then(|p| p.wayland);
        let daemon_manager = Arc::new(
            DaemonManager::with_defaults()
                .expect("failed to initialize Magic Pointer daemon manager"),
        );

        let state = AppState::new(Arc::clone(&daemon_manager), bridge, wayland);
        if let Err(err) = daemon_manager.start() {
            eprintln!("magic-pointer: failed to auto-start Python daemon: {err}");
        } else {
            let info = daemon_manager.info();
            state
                .panic_controller
                .set_daemon_target(info.port, info.token);
        }

        let panic_controller = Arc::clone(&state.panic_controller);
        let click_through = Arc::clone(&state.click_through);

        tauri::Builder::default()
            .manage(state)
            .setup(move |app| {
                if let Some(window) = app.get_webview_window("overlay") {
                    // Enforce strict idle click-through immediately at launch.
                    if let Err(err) = window.set_ignore_cursor_events(true) {
                        eprintln!(
                            "magic-pointer: failed to enable startup click-through: {err}"
                        );
                    }
                }

                // Restore strict idle click-through whenever global Esc abort fires.
                let handle = app.handle().clone();
                let click_through_flag = Arc::clone(&click_through);
                panic_controller.set_callback(move || {
                    click_through_flag.store(true, Ordering::SeqCst);
                    if let Some(window) = handle.get_webview_window("overlay") {
                        let _ = window.set_ignore_cursor_events(true);
                    }
                });

                #[cfg(feature = "global-hook")]
                {
                    let _ = panic::start_esc_panic_hook(Arc::clone(&panic_controller));
                    let _ = start_wiggle_summon_hook(app.handle().clone());
                }

                Ok(())
            })
            .invoke_handler(tauri::generate_handler![
                summon_overlay,
                set_click_through,
                get_daemon_info,
                get_active_window,
                capture_monitor,
                abort_execution,
                inject_action,
            ])
            .run(tauri::generate_context!())
            .expect("error while running Magic Pointer desktop shell");
    }
}

#[cfg(feature = "tauri-app")]
pub fn run() {
    tauri_app::run();
}

#[cfg(not(feature = "tauri-app"))]
pub fn run() {
    println!("Magic Pointer desktop shell built without `tauri-app` feature; rebuild with `--features desktop-full` for the overlay GUI.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_bridge::{ActiveWindowInfo, InputAction, OsBridgeError, PermissionStatus, ScreenCapture};

    struct StubBridge {
        monitors: Vec<MonitorBounds>,
    }

    impl OsBridge for StubBridge {
        fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError> {
            Ok(self.monitors.clone())
        }

        fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError> {
            Ok(ActiveWindowInfo {
                app_name: "Test".to_string(),
                window_title: "Window".to_string(),
                process_id: Some(1),
                monitor_id: Some("primary".to_string()),
            })
        }

        fn capture_monitor(&self, _monitor_id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
            Err(OsBridgeError::Unsupported("stub".to_string()))
        }

        fn inject_action(&self, _action: &InputAction) -> Result<(), OsBridgeError> {
            Ok(())
        }

        fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError> {
            Ok(PermissionStatus {
                accessibility: true,
                screen_recording: true,
                input_injection: true,
                details: vec![],
                wayland: None,
            })
        }
    }

    #[test]
    fn test_compute_overlay_position_anchors_and_clamps_on_normal_compositor() {
        let monitor = MonitorBounds {
            id: "DP-1".to_string(),
            x: 1920,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        let pos = compute_overlay_position((2100, 100), &monitor, 520, 420, None);
        assert_eq!(pos.mode, "cursor_anchored");
        assert_eq!((pos.x, pos.y), (2124, 124));

        // Near bottom-right corner clamps cleanly inside monitor.
        let clamped = compute_overlay_position((3830, 1070), &monitor, 520, 420, None);
        assert_eq!(clamped.mode, "cursor_anchored");
        assert_eq!((clamped.x, clamped.y), (3320, 660));
    }

    #[test]
    fn test_compute_overlay_position_falls_back_to_center_on_wayland_restriction() {
        let monitor = MonitorBounds {
            id: "primary".to_string(),
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_factor: 1.0,
        };
        let wayland = WaylandCapability {
            is_wayland: true,
            ydotool_ready: false,
            compositor: "GNOME".to_string(),
            placement_restricted: true,
        };
        let pos = compute_overlay_position((100, 100), &monitor, 520, 420, Some(&wayland));
        assert_eq!(pos.mode, "centered_fallback");
        assert_eq!((pos.x, pos.y), (700, 330));
    }

    #[test]
    fn test_app_state_click_through_summon_and_abort_lifecycle() {
        let daemon = Arc::new(DaemonManager::new(DaemonLaunchConfig::default()).unwrap());
        let bridge = Box::new(StubBridge {
            monitors: vec![MonitorBounds {
                id: "primary".to_string(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_factor: 1.0,
            }],
        });
        let restricted = Some(WaylandCapability {
            is_wayland: true,
            ydotool_ready: false,
            compositor: "GNOME".to_string(),
            placement_restricted: true,
        });

        let state = AppState::new(daemon, bridge, restricted);
        // Idle starts strictly click-through.
        assert!(state.is_click_through());

        let summoned = resolve_summon_state(&state, Some(0.1), Some(0.1), Some("primary"));
        assert!(!summoned.click_through);
        assert!(summoned.placement_restricted);
        assert_eq!(summoned.position.mode, "centered_fallback");
        assert!(!state.is_click_through());

        // Abort sets panic flag and restores strict idle click-through.
        assert!(abort_execution_state(&state));
        assert!(state.panic_controller.is_aborted());
        assert!(state.is_click_through());
    }

    #[test]
    fn test_get_active_window_info_and_encode_base64() {
        let daemon = Arc::new(DaemonManager::new(DaemonLaunchConfig::default()).unwrap());
        let bridge = Box::new(StubBridge {
            monitors: vec![MonitorBounds {
                id: "primary".to_string(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_factor: 1.0,
            }],
        });
        let state = AppState::new(daemon, bridge, None);

        let info = get_active_window_info(&state).expect("active window should succeed");
        assert_eq!(info.app_name, "Test");
        assert_eq!(info.window_title, "Window");
        assert_eq!(info.process_id, Some(1));
        assert_eq!(info.monitor_id.as_deref(), Some("primary"));

        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"Magic!"), "TWFnaWMh");
    }

    #[test]
    fn test_execute_input_action_and_summon_payload() {
        struct RecordingBridge {
            injected: Mutex<Vec<InputAction>>,
            fail: bool,
        }

        impl OsBridge for RecordingBridge {
            fn monitors(&self) -> Result<Vec<MonitorBounds>, OsBridgeError> {
                Ok(Vec::new())
            }

            fn active_window(&self) -> Result<ActiveWindowInfo, OsBridgeError> {
                Err(OsBridgeError::Unsupported("stub".to_string()))
            }

            fn capture_monitor(&self, _id: Option<&str>) -> Result<ScreenCapture, OsBridgeError> {
                Err(OsBridgeError::Unsupported("stub".to_string()))
            }

            fn inject_action(&self, action: &InputAction) -> Result<(), OsBridgeError> {
                if self.fail {
                    return Err(OsBridgeError::InjectionFailed("blocked".to_string()));
                }
                self.injected.lock().unwrap().push(action.clone());
                Ok(())
            }

            fn check_permissions(&self) -> Result<PermissionStatus, OsBridgeError> {
                Err(OsBridgeError::Unsupported("stub".to_string()))
            }
        }

        let bridge = RecordingBridge {
            injected: Mutex::new(Vec::new()),
            fail: false,
        };
        let click = InputAction::Click {
            target: os_bridge::NormalizedPoint {
                x: 0.25,
                y: 0.75,
                monitor_id: "DP-2".to_string(),
            },
        };
        execute_input_action(&bridge, &click).expect("inject should succeed");
        assert_eq!(*bridge.injected.lock().unwrap(), vec![click.clone()]);

        let failing_bridge = RecordingBridge {
            injected: Mutex::new(Vec::new()),
            fail: true,
        };
        let err = execute_input_action(&failing_bridge, &click).unwrap_err();
        assert!(err.contains("blocked"));

        assert_eq!(SUMMON_EVENT_NAME, "magic-pointer://summon");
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
        let payload = build_summon_event_payload((3200, 720), &monitors, "wiggle");
        assert_eq!(payload.monitor_id, "DP-2");
        assert_eq!(payload.source, "wiggle");
        assert!((payload.cursor_x - 0.5).abs() < 1e-3);
        assert!((payload.cursor_y - 0.5).abs() < 1e-3);
    }
}
