use std::collections::VecDeque;
use std::time::Instant;

/// Configuration thresholds for detecting rapid cursor wiggle gestures.
#[derive(Debug, Clone, PartialEq)]
pub struct WiggleConfig {
    /// Sliding window duration in milliseconds within which reversals must occur.
    pub window_ms: u64,
    /// Number of direction reversals required inside `window_ms` to trigger.
    pub min_reversals: usize,
    /// Minimum horizontal travel in pixels before registering a direction step.
    pub min_delta_px: f64,
    /// Minimum delay after a trigger before another wiggle can fire.
    pub cooldown_ms: u64,
}

impl Default for WiggleConfig {
    fn default() -> Self {
        Self {
            window_ms: 600,
            min_reversals: 4,
            min_delta_px: 12.0,
            cooldown_ms: 1200,
        }
    }
}

/// Detects rapid back-and-forth horizontal cursor oscillations within a
/// sliding time window (default `600ms`).
pub struct WiggleDetector {
    config: WiggleConfig,
    anchor_x: Option<f64>,
    last_dir: i8,
    last_move_ms: Option<u64>,
    last_trigger_ms: Option<u64>,
    reversals: VecDeque<u64>,
    origin: Instant,
}

impl Default for WiggleDetector {
    fn default() -> Self {
        Self::new(WiggleConfig::default())
    }
}

impl WiggleDetector {
    pub fn new(config: WiggleConfig) -> Self {
        Self {
            config,
            anchor_x: None,
            last_dir: 0,
            last_move_ms: None,
            last_trigger_ms: None,
            reversals: VecDeque::new(),
            origin: Instant::now(),
        }
    }

    pub fn config(&self) -> &WiggleConfig {
        &self.config
    }

    /// Clears recorded cursor motion and reversal history (preserving cooldown).
    pub fn reset_motion(&mut self) {
        self.anchor_x = None;
        self.last_dir = 0;
        self.last_move_ms = None;
        self.reversals.clear();
    }

    /// Records a cursor sample using the detector's monotonic wall clock.
    pub fn record_now(&mut self, x: f64, y: f64) -> bool {
        let ts_ms = self.origin.elapsed().as_millis() as u64;
        self.record_position(x, y, ts_ms)
    }

    /// Records a cursor sample at an explicit monotonic timestamp in milliseconds.
    /// Returns `true` when rapid oscillation triggers a summon gesture.
    pub fn record_position(&mut self, x: f64, y: f64, timestamp_ms: u64) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }

        if let Some(prev_ms) = self.last_move_ms {
            if timestamp_ms < prev_ms {
                return false;
            }
            if timestamp_ms.saturating_sub(prev_ms) > self.config.window_ms {
                self.reversals.clear();
                self.last_dir = 0;
                self.anchor_x = Some(x);
                self.last_move_ms = Some(timestamp_ms);
                return false;
            }
        }

        let cutoff = timestamp_ms.saturating_sub(self.config.window_ms);
        while let Some(&front) = self.reversals.front() {
            if front < cutoff {
                self.reversals.pop_front();
            } else {
                break;
            }
        }

        let Some(anchor) = self.anchor_x else {
            self.anchor_x = Some(x);
            self.last_move_ms = Some(timestamp_ms);
            return false;
        };

        let dx = x - anchor;
        if dx.abs() < self.config.min_delta_px {
            return false;
        }

        let dir = if dx > 0.0 { 1 } else { -1 };
        self.anchor_x = Some(x);
        self.last_move_ms = Some(timestamp_ms);

        if self.last_dir != 0 && dir != self.last_dir {
            self.reversals.push_back(timestamp_ms);
        }
        self.last_dir = dir;

        if let Some(last_trigger) = self.last_trigger_ms {
            if timestamp_ms.saturating_sub(last_trigger) < self.config.cooldown_ms {
                return false;
            }
        }

        if self.reversals.len() >= self.config.min_reversals {
            self.reversals.clear();
            self.last_dir = 0;
            self.last_trigger_ms = Some(timestamp_ms);
            return true;
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wiggle_detector_triggers_on_rapid_oscillation() {
        let mut detector = WiggleDetector::default();
        let rapid_points = [
            (0_u64, 100.0),
            (60, 180.0),
            (120, 100.0), // reversal 1
            (180, 180.0), // reversal 2
            (240, 100.0), // reversal 3
            (300, 180.0), // reversal 4
        ];

        let mut triggered = false;
        for (ts, x) in rapid_points {
            if detector.record_position(x, 200.0, ts) {
                triggered = true;
            }
        }
        assert!(
            triggered,
            "expected wiggle trigger on 4 horizontal reversals within 400ms"
        );

        let mut smooth_detector = WiggleDetector::default();
        let mut smooth_triggered = false;
        for step in 0..20_u64 {
            if smooth_detector.record_position((step * 25) as f64, 200.0, step * 40) {
                smooth_triggered = true;
            }
        }
        assert!(
            !smooth_triggered,
            "smooth linear motion must not trigger wiggle"
        );
    }

    #[test]
    fn test_wiggle_detector_ignores_slow_reversals_jitter_and_enforces_cooldown() {
        let mut detector = WiggleDetector::default();

        // Slow reversals spaced across >600ms window must not trigger.
        let slow_points = [
            (0_u64, 100.0),
            (250, 200.0),
            (500, 100.0),
            (750, 200.0),
            (1000, 100.0),
            (1250, 200.0),
        ];
        for (ts, x) in slow_points {
            assert!(!detector.record_position(x, 100.0, ts));
        }

        // Micro-jitter below min_delta_px must not trigger.
        let mut jitter_detector = WiggleDetector::default();
        for i in 0..12_u64 {
            let x = if i % 2 == 0 { 100.0 } else { 105.0 };
            assert!(!jitter_detector.record_position(x, 100.0, i * 20));
        }

        // Non-finite coordinates must be ignored gracefully.
        assert!(!jitter_detector.record_position(f64::NAN, 100.0, 300));
        assert!(!jitter_detector.record_position(100.0, f64::INFINITY, 320));

        // Cooldown suppresses an immediate second trigger.
        let mut cd_detector = WiggleDetector::default();
        let wave = [
            (0_u64, 100.0),
            (50, 160.0),
            (100, 100.0),
            (150, 160.0),
            (200, 100.0),
            (250, 160.0),
        ];
        assert!(wave
            .iter()
            .any(|&(ts, x)| cd_detector.record_position(x, 0.0, ts)));

        // Within 1200ms cooldown -> suppressed.
        for &(ts, x) in &wave {
            assert!(!cd_detector.record_position(x, 0.0, ts + 400));
        }

        // After cooldown expires -> triggers again.
        assert!(wave
            .iter()
            .any(|&(ts, x)| cd_detector.record_position(x, 0.0, ts + 2000)));
    }
}
