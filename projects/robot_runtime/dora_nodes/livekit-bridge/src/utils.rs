use std::time::{Duration, Instant};
use tracing::info;

/// Tracks FPS for each video topic
///
/// Monitors frame publishing/consuming rate and logs performance metrics
/// for video streams. Calculates and reports FPS every second.
#[derive(Debug)]
pub struct FpsTracker {
    frame_count: u64,
    last_time: Instant,
}

impl Default for FpsTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FpsTracker {
    /// Create a new FPS tracker
    pub fn new() -> Self {
        Self {
            frame_count: 0,
            last_time: Instant::now(),
        }
    }

    /// Update frame count and log FPS every second
    ///
    /// # Arguments
    /// * `topic` - The topic name for logging
    /// * `prefix` - The prefix to use in the log message (e.g. "Publishing" or "Receiving")
    pub fn update(&mut self, topic: &str, prefix: &str) {
        self.frame_count += 1;
        let now = Instant::now();
        let duration = now.duration_since(self.last_time);

        if duration >= Duration::from_secs(1) {
            let fps = self.frame_count as f64 / duration.as_secs_f64();
            info!("{} FPS for {}: {:.2}", prefix, topic, fps);
            self.frame_count = 0;
            self.last_time = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_fps_tracker_initialization() {
        let tracker = FpsTracker::new();
        assert_eq!(tracker.frame_count, 0);
        assert_ne!(tracker.last_time, Instant::now());
    }

    #[test]
    fn test_fps_tracker_update() {
        let mut tracker = FpsTracker::new();

        // First update should set initial values
        tracker.update("test", "test");
        assert_eq!(tracker.frame_count, 1);
        assert!(tracker.last_time < Instant::now());

        // Wait a bit to ensure time difference
        thread::sleep(Duration::from_millis(100));

        // Second update should calculate FPS
        tracker.update("test", "test");
        assert_eq!(tracker.frame_count, 2);
    }

    #[test]
    fn test_fps_tracker_reset() {
        let mut tracker = FpsTracker::new();

        // Update a few times
        tracker.update("test", "test");
        tracker.update("test", "test");
        tracker.update("test", "test");

        // Reset
        tracker.frame_count = 0;
        tracker.last_time = Instant::now();

        assert_eq!(tracker.frame_count, 0);
        assert_ne!(tracker.last_time, Instant::now());
    }

    #[test]
    fn test_fps_tracker_calculation() {
        let mut tracker = FpsTracker::new();

        // Update 10 times with 100ms intervals
        for _ in 0..10 {
            tracker.update("test", "test");
            thread::sleep(Duration::from_millis(100));
        }

        // FPS should be around 10 (1 frame per 100ms)
        let now = Instant::now();
        let duration = now.duration_since(tracker.last_time);
        let calculated_fps = 10.0;
        let actual_fps = tracker.frame_count as f64 / duration.as_secs_f64();
        assert!((actual_fps - calculated_fps).abs() < 1.0);
    }
}
