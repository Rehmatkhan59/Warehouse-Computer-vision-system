"""
Performance metrics and monitoring utilities.

Includes FPS counter, latency tracking, and other performance metrics.
"""

import time
from collections import deque
from typing import Optional
import numpy as np


class FPSCounter:
    """
    Calculate frames per second (FPS) for video processing.
    
    Uses a sliding window approach for smooth FPS calculation.
    
    Example:
        >>> fps_counter = FPSCounter()
        >>> while True:
        ...     # Process frame
        ...     fps = fps_counter.update()
        ...     print(f"FPS: {fps:.1f}")
    """
    
    def __init__(self, window_size: int = 30):
        """
        Initialize FPS counter.
        
        Args:
            window_size: Number of frames to average over.
        """
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = time.time()
        self.fps = 0.0
    
    def update(self) -> float:
        """
        Update FPS calculation with new frame.
        
        Returns:
            Current FPS value.
        """
        current_time = time.time()
        delta = current_time - self.last_time
        self.last_time = current_time
        
        self.frame_times.append(delta)
        
        if len(self.frame_times) > 1:
            avg_time = np.mean(self.frame_times)
            self.fps = 1.0 / avg_time if avg_time > 0 else 0.0
        
        return self.fps
    
    def get_fps(self) -> float:
        """Get current FPS without updating."""
        return self.fps
    
    def reset(self) -> None:
        """Reset FPS counter."""
        self.frame_times.clear()
        self.last_time = time.time()
        self.fps = 0.0


class LatencyTracker:
    """
    Track processing latency for different pipeline stages.
    
    Example:
        >>> tracker = LatencyTracker()
        >>> with tracker.measure('detection'):
        ...     # Run detection
        ...     detections = detector.detect(frame)
        >>> print(tracker.get_stats())
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize latency tracker.
        
        Args:
            window_size: Number of measurements to keep per stage.
        """
        self.window_size = window_size
        self.latencies = {}
    
    def measure(self, stage_name: str):
        """
        Context manager for measuring latency.
        
        Args:
            stage_name: Name of the processing stage.
            
        Example:
            >>> with tracker.measure('preprocessing'):
            ...     preprocess_image(frame)
        """
        return _LatencyContext(self, stage_name)
    
    def record(self, stage_name: str, latency_ms: float) -> None:
        """
        Record a latency measurement.
        
        Args:
            stage_name: Name of the stage.
            latency_ms: Latency in milliseconds.
        """
        if stage_name not in self.latencies:
            self.latencies[stage_name] = deque(maxlen=self.window_size)
        
        self.latencies[stage_name].append(latency_ms)
    
    def get_stats(self, stage_name: Optional[str] = None) -> dict:
        """
        Get statistics for a stage or all stages.
        
        Args:
            stage_name: Specific stage name, or None for all stages.
            
        Returns:
            Dictionary with min, max, mean, p95, p99 latencies.
        """
        if stage_name:
            return self._calculate_stats(stage_name)
        
        return {
            stage: self._calculate_stats(stage)
            for stage in self.latencies.keys()
        }
    
    def _calculate_stats(self, stage_name: str) -> dict:
        """Calculate statistics for a single stage."""
        if stage_name not in self.latencies or not self.latencies[stage_name]:
            return {}
        
        values = np.array(self.latencies[stage_name])
        
        return {
            'min_ms': float(np.min(values)),
            'max_ms': float(np.max(values)),
            'mean_ms': float(np.mean(values)),
            'median_ms': float(np.median(values)),
            'p95_ms': float(np.percentile(values, 95)),
            'p99_ms': float(np.percentile(values, 99)),
            'std_ms': float(np.std(values))
        }


class _LatencyContext:
    """Context manager for latency measurement."""
    
    def __init__(self, tracker: LatencyTracker, stage_name: str):
        self.tracker = tracker
        self.stage_name = stage_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (time.time() - self.start_time) * 1000  # Convert to ms
        self.tracker.record(self.stage_name, elapsed)


if __name__ == "__main__":
    # Test FPS counter
    fps_counter = FPSCounter()
    
    print("Testing FPS counter (simulating 30 FPS)...")
    for i in range(100):
        time.sleep(1/30)  # Simulate 30 FPS
        fps = fps_counter.update()
        if i % 30 == 0:
            print(f"Frame {i}: FPS = {fps:.2f}")
    
    # Test latency tracker
    tracker = LatencyTracker()
    
    print("\nTesting latency tracker...")
    for i in range(10):
        with tracker.measure('test_stage'):
            time.sleep(0.01)  # Simulate 10ms processing
    
    stats = tracker.get_stats('test_stage')
    print(f"Latency stats: {stats}")