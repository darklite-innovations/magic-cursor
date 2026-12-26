use serde::{Deserialize, Serialize};

/// Bounding rectangle and DPI scale factor for a physical display monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorBounds {
    pub id: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
}

impl MonitorBounds {
    /// Returns true if the given physical point lies within this monitor's bounds.
    pub fn contains_physical(&self, px: i32, py: i32) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let max_x = self.x.saturating_add((self.width - 1) as i32);
        let max_y = self.y.saturating_add((self.height - 1) as i32);
        px >= self.x && px <= max_x && py >= self.y && py <= max_y
    }
}

/// Resolution- and DPI-independent normalized coordinate in `[0.0, 1.0]` for a monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPoint {
    pub x: f64,
    pub y: f64,
    pub monitor_id: String,
}

fn clamp_unit(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

/// Converts normalized `[0.0, 1.0]` monitor coordinates to physical desktop pixel coordinates.
///
/// Out-of-range values (including `NaN` or infinities) are safely clamped to `[0.0, 1.0]`
/// so the returned coordinates always lie within `[monitor.x, monitor.x + monitor.width - 1]`
/// and `[monitor.y, monitor.y + monitor.height - 1]` without panicking.
pub fn normalized_to_physical(nx: f64, ny: f64, monitor: &MonitorBounds) -> (i32, i32) {
    let cx = clamp_unit(nx);
    let cy = clamp_unit(ny);

    let dx = if monitor.width <= 1 {
        0
    } else {
        (cx * (monitor.width - 1) as f64).round() as i32
    };
    let dy = if monitor.height <= 1 {
        0
    } else {
        (cy * (monitor.height - 1) as f64).round() as i32
    };

    (monitor.x.saturating_add(dx), monitor.y.saturating_add(dy))
}

/// Converts physical desktop pixel coordinates to normalized `[0.0, 1.0]` monitor coordinates.
pub fn physical_to_normalized(px: i32, py: i32, monitor: &MonitorBounds) -> (f64, f64) {
    let nx = if monitor.width <= 1 {
        0.0
    } else {
        let rel_x = (px as f64) - (monitor.x as f64);
        (rel_x / (monitor.width - 1) as f64).clamp(0.0, 1.0)
    };
    let ny = if monitor.height <= 1 {
        0.0
    } else {
        let rel_y = (py as f64) - (monitor.y as f64);
        (rel_y / (monitor.height - 1) as f64).clamp(0.0, 1.0)
    };

    (nx, ny)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalized_roundtrip_on_scaled_secondary_monitor() {
        let monitor = MonitorBounds {
            id: "DP-2".to_string(),
            x: 1920,
            y: 0,
            width: 2560,
            height: 1440,
            scale_factor: 1.5,
        };
        let (px, py) = normalized_to_physical(0.5, 0.5, &monitor);
        assert_eq!((px, py), (3200, 720));

        let (nx, ny) = physical_to_normalized(px, py, &monitor);
        assert!((nx - 0.5).abs() < 1e-3, "nx={nx} expected ~0.5");
        assert!((ny - 0.5).abs() < 1e-3, "ny={ny} expected ~0.5");
    }

    #[test]
    fn test_normalized_clamps_out_of_range() {
        let monitor = MonitorBounds {
            id: "DP-2".to_string(),
            x: 1920,
            y: 0,
            width: 2560,
            height: 1440,
            scale_factor: 1.5,
        };
        let (px, py) = normalized_to_physical(-0.2, 1.4, &monitor);
        assert_eq!((px, py), (1920, 1439));
    }

    #[test]
    fn test_normalized_corners_and_non_finite_values() {
        let monitor = MonitorBounds {
            id: "HDMI-1".to_string(),
            x: -1080,
            y: 120,
            width: 1080,
            height: 1920,
            scale_factor: 1.0,
        };

        assert_eq!(normalized_to_physical(0.0, 0.0, &monitor), (-1080, 120));
        assert_eq!(normalized_to_physical(1.0, 1.0, &monitor), (-1, 2039));
        assert_eq!(
            normalized_to_physical(f64::NAN, f64::INFINITY, &monitor),
            (-1080, 2039)
        );
        assert_eq!(
            normalized_to_physical(f64::NEG_INFINITY, -5.0, &monitor),
            (-1080, 120)
        );

        let zero_mon = MonitorBounds {
            id: "zero".to_string(),
            x: 10,
            y: 20,
            width: 0,
            height: 0,
            scale_factor: 1.0,
        };
        assert_eq!(normalized_to_physical(0.5, 0.5, &zero_mon), (10, 20));
        assert_eq!(physical_to_normalized(10, 20, &zero_mon), (0.0, 0.0));
    }
}
