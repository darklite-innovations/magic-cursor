pub mod daemon_manager;
pub mod os_bridge;
pub mod panic;
pub mod wiggle;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

pub use daemon_manager::{DaemonInfo, DaemonLaunchConfig, DaemonManager};
pub use os_bridge::{normalized_to_physical, MonitorBounds, OsBridge, WaylandCapability};
pub use panic::PanicController;
pub use wiggle::{WiggleConfig, WiggleDetector};

pub const DEFAULT_OVERLAY_WIDTH: u32 = 520;
pub const DEFAULT_OVERLAY_HEIGHT: u32 = 420;
pub const CURSOR_OFFSET_X: i32 = 24;
pub const CURSOR_OFFSET_Y: i32 = 24;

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
        let result = resolve_summon_state(
            &state,
            cursor_x,
            cursor_y,
            monitor_id.as_deref(),
        );

        window
            .set_ignore_cursor_events(false)
            .map_err(|e| format!("failed to disable click-through: {e}"))?;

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
        state.set_click_through_flag(ignore);
        window
            .set_ignore_cursor_events(ignore)
            .map_err(|e| format!("failed to set click-through={ignore}: {e}"))?;
        Ok(ignore)
    }

    #[tauri::command]
    fn get_daemon_info(state: tauri::State<'_, AppState>) -> Result<DaemonInfo, String> {
        Ok(state.daemon_manager.info())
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
                    let _ = window.set_ignore_cursor_events(true);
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
                let _ = panic::start_esc_panic_hook(Arc::clone(&panic_controller));

                Ok(())
            })
            .invoke_handler(tauri::generate_handler![
                summon_overlay,
                set_click_through,
                get_daemon_info,
                abort_execution,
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
}
