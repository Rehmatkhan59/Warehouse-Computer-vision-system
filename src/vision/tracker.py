"""
This module tracks detected objects across multiple frames,
maintaining unique IDs and trajectories for each object.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment

from config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ObjectTracker:
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3
    ):
        
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.next_id = 0
        self.tracks: Dict[int, Track] = {}
        
        logger.info(f"ObjectTracker initialized (max_age={max_age}, min_hits={min_hits})")
    
    def update(self, detections: List[Dict]) -> List[Dict]:
       
        for track_id in list(self.tracks.keys()):
            self.tracks[track_id].predict()
        
        if detections and self.tracks:
            matched, unmatched_dets, unmatched_tracks = self._match_detections(detections)
        else:
            matched = []
            unmatched_dets = list(range(len(detections)))
            unmatched_tracks = list(self.tracks.keys())
        
        for det_idx, track_id in matched:
            self.tracks[track_id].update(detections[det_idx])
        
        for det_idx in unmatched_dets:
            self._create_track(detections[det_idx])
        
        for track_id in unmatched_tracks:
            self.tracks[track_id].mark_missed()
            if self.tracks[track_id].time_since_update > self.max_age:
                del self.tracks[track_id]
        
        tracked_objects = []
        for track_id, track in self.tracks.items():
            if track.hits >= self.min_hits:
                obj = track.to_dict()
                obj['track_id'] = track_id
                tracked_objects.append(obj)
        
        logger.debug(f"Tracking {len(tracked_objects)} objects")
        return tracked_objects
    
    def _match_detections(
        self, 
        detections: List[Dict]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        
        iou_matrix = np.zeros((len(detections), len(self.tracks)))
        
        track_ids = list(self.tracks.keys())
        for d, det in enumerate(detections):
            for t, track_id in enumerate(track_ids):
                iou_matrix[d, t] = self._calculate_iou(
                    det['bbox'],
                    self.tracks[track_id].bbox
                )
        
        if iou_matrix.size > 0:
            row_indices, col_indices = linear_sum_assignment(-iou_matrix)
            
            matched_pairs = []
            for row, col in zip(row_indices, col_indices):
                if iou_matrix[row, col] >= self.iou_threshold:
                    matched_pairs.append((row, track_ids[col]))
            
            unmatched_dets = [d for d in range(len(detections)) 
                            if d not in row_indices or 
                            iou_matrix[d, col_indices[list(row_indices).index(d)]] < self.iou_threshold]
            
            unmatched_tracks = [track_ids[t] for t in range(len(track_ids))
                              if t not in col_indices or
                              iou_matrix[row_indices[list(col_indices).index(t)], t] < self.iou_threshold]
        else:
            matched_pairs = []
            unmatched_dets = list(range(len(detections)))
            unmatched_tracks = track_ids
        
        return matched_pairs, unmatched_dets, unmatched_tracks
    
    @staticmethod
    def _calculate_iou(bbox1: List[int], bbox2: List[int]) -> float:
        
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0
    
    def _create_track(self, detection: Dict) -> None:
       
        track_id = self.next_id
        self.tracks[track_id] = Track(detection)
        self.next_id += 1
        logger.debug(f"Created new track {track_id}")
    
    def get_track_count(self) -> int:
        """Get number of active tracks."""
        return sum(1 for track in self.tracks.values() if track.hits >= self.min_hits)
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.tracks.clear()
        self.next_id = 0
        logger.info("Tracker reset")


class Track:
    def __init__(self, detection: Dict, trajectory_length: int = 30):
        
        self.bbox = detection['bbox']
        self.class_id = detection['class_id']
        self.class_name = detection['class_name']
        self.confidence = detection['confidence']
        
        self.hits = 1
        self.time_since_update = 0
        self.age = 0
        
        self.trajectory = deque(maxlen=trajectory_length)
        self.trajectory.append(detection['center'])
        
        self.velocity = (0.0, 0.0)
    
    def predict(self) -> None:
        
        self.age += 1
        if self.velocity != (0.0, 0.0):
            x1, y1, x2, y2 = self.bbox
            vx, vy = self.velocity
            
            self.bbox = [
                int(x1 + vx),
                int(y1 + vy),
                int(x2 + vx),
                int(y2 + vy)
            ]
    
    def update(self, detection: Dict) -> None:
        
        self.time_since_update = 0
        self.hits += 1
        
        old_center = self._get_center(self.bbox)
        self.bbox = detection['bbox']
        self.confidence = detection['confidence']
        
        new_center = detection['center']
        self.trajectory.append(new_center)
    
        if len(self.trajectory) >= 2:
            self.velocity = (
                new_center[0] - old_center[0],
                new_center[1] - old_center[1]
            )
    
    def mark_missed(self) -> None:
        self.time_since_update += 1
    
    @staticmethod
    def _get_center(bbox: List[int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def to_dict(self) -> Dict:
       
        return {
            'bbox': self.bbox,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'center': self._get_center(self.bbox),
            'velocity': self.velocity,
            'trajectory': list(self.trajectory),
            'age': self.age,
            'hits': self.hits
        }


if __name__ == "__main__":
    tracker = ObjectTracker()
    
    frame_detections = [
        # Frame 1
        [{'bbox': [100, 100, 200, 200], 'class_id': 0, 'class_name': 'box', 
          'confidence': 0.9, 'center': (150, 150)}],
        # Frame 2 (same object moved)
        [{'bbox': [110, 110, 210, 210], 'class_id': 0, 'class_name': 'box',
          'confidence': 0.9, 'center': (160, 160)}],
        # Frame 3
        [{'bbox': [120, 120, 220, 220], 'class_id': 0, 'class_name': 'box',
          'confidence': 0.9, 'center': (170, 170)}],
    ]
    
    for i, detections in enumerate(frame_detections):
        tracked = tracker.update(detections)
        print(f"\nFrame {i+1}:")
        for obj in tracked:
            print(f"  ID {obj['track_id']}: {obj['class_name']} at {obj['center']}, "
                  f"velocity {obj['velocity']}")