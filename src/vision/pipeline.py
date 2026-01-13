""" 
This module combines detection, tracking and scene understanding into a unified,
modular processing pipeline for real-time video analysis. 

"""

import cv2
import numpy as np
import time
from typing import Dict, List, Optional, Tuple
from collections import deque
from src.vision.detector import ObjectDetector
from src.vision.tracker import ObjectTracker
from src.utils.logger import get_logger
from src.utils.metrics import FPSCounter
from config.settings import settings

logger = get_logger(__name__)

class VisionPipeline:
    
    def __init__(
        self,
        enable_tracking: bool = True,
        enable_scene_analysis: bool = True,
        enable_visualization: bool = True,
        max_dimension: int = 1280  
    ):
        
        logger.info("Initializing Vision Pipeline...")
        
        self.detector = ObjectDetector()
        self.tracker = ObjectTracker() if enable_tracking else None
        self.fps_counter = FPSCounter() 
        self.enable_tracking = enable_tracking
        self.enable_scene_analysis = enable_scene_analysis
        self.enable_visualization = enable_visualization
        self.max_dimension = max_dimension
        self.original_dims = None
        self.processed_dims = None
        
        self.processing_times = {
            'detection': deque(maxlen=100),
            'tracking': deque(maxlen=100),
            'scene_analysis': deque(maxlen=100),
            'total': deque(maxlen=100)
        }
        logger.info("Vision Pipeline initialized successfully")
    
    def process_frame(
        self,
        frame: np.ndarray,
        return_visualization: bool = False
    ) -> Dict:
        
        start_time = time.time()
        
        self.original_dims = frame.shape[:2] 
        
        processed_frame, scale_factor = self._preprocess_improved(frame)
        self.processed_dims = processed_frame.shape[:2]
        
        det_start = time.time()
        detections = self.detector.detect(processed_frame)
        det_time = (time.time() - det_start) * 1000
        self.processing_times['detection'].append(det_time)
        
        detections = self._scale_detections(detections, scale_factor)
        
        tracked_objects = None
        if self.enable_tracking and self.tracker:
            track_start = time.time()
            tracked_objects = self.tracker.update(detections)
            track_time = (time.time() - track_start) * 1000
            self.processing_times['tracking'].append(track_time)
        
        scene_info = None
        if self.enable_scene_analysis:
            scene_start = time.time()
            scene_info = self._analyze_scene(
                tracked_objects if tracked_objects else detections,
                frame.shape
            )
            scene_time = (time.time() - scene_start) * 1000
            self.processing_times['scene_analysis'].append(scene_time)
        
        total_time = (time.time() - start_time) * 1000
        self.processing_times['total'].append(total_time)
        fps = self.fps_counter.update()
        
        results = {
            'detections': detections,
            'tracked_objects': tracked_objects,
            'scene_info': scene_info,
            'fps': fps,
            'processing_time_ms': total_time,
            'performance': self._get_performance_stats()
        }
        
        if return_visualization or self.enable_visualization:
            vis_frame = self._create_visualization(
                frame,
                detections,
                tracked_objects,
                scene_info,
                fps
            )
            results['visualization'] = vis_frame
        
        return results
    
    def _preprocess_improved(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        
        height, width = frame.shape[:2]
        
        if max(height, width) > self.max_dimension:
            if height > width:
                scale_factor = self.max_dimension / height
                new_height = self.max_dimension
                new_width = int(width * scale_factor)
            else:
                scale_factor = self.max_dimension / width
                new_width = self.max_dimension
                new_height = int(height * scale_factor)
            
            resized = cv2.resize(frame, (new_width, new_height), 
                               interpolation=cv2.INTER_LINEAR)
            
            logger.debug(f"Resized frame from {width}x{height} to {new_width}x{new_height}")
            return resized, scale_factor
        
        return frame, 1.0
    
    def _scale_detections(self, detections: List[Dict], scale_factor: float) -> List[Dict]:
        if scale_factor == 1.0:
            return detections
        
        scaled_detections = []
        inverse_scale = 1.0 / scale_factor
        
        for det in detections:
            scaled_det = det.copy()
            
            x1, y1, x2, y2 = det['bbox']
            scaled_det['bbox'] = [
                int(x1 * inverse_scale),
                int(y1 * inverse_scale),
                int(x2 * inverse_scale),
                int(y2 * inverse_scale)
            ]
            
            cx, cy = det['center']
            scaled_det['center'] = (cx * inverse_scale, cy * inverse_scale)
            scaled_detections.append(scaled_det)
        
        return scaled_detections
    
    def _analyze_scene(
        self,
        objects: List[Dict],
        frame_shape: Tuple[int, int, int]
    ) -> Dict:
        
        height, width = frame_shape[:2]
        
        object_counts = {}
        for obj in objects:
            class_name = obj['class_name']
            object_counts[class_name] = object_counts.get(class_name, 0) + 1
        
        obstacle_classes = {'person', 'forklift', 'vehicle', 'obstacle', 'chair', 'couch'}
        obstacles = [
            obj for obj in objects
            if obj['class_name'] in obstacle_classes
        ]
        frame_area = width * height
        total_obj_area = sum(
            (obj['bbox'][2] - obj['bbox'][0]) * (obj['bbox'][3] - obj['bbox'][1])
            for obj in objects
        )
        density = total_obj_area / frame_area if frame_area > 0 else 0
        alerts = self._generate_alerts(objects, obstacles, frame_shape)
        safe_zones = self._identify_safe_zones(obstacles, frame_shape)
        
        return {
            'object_counts': object_counts,
            'total_objects': len(objects),
            'obstacles': obstacles,
            'obstacle_count': len(obstacles),
            'density': density,
            'safe_zones': safe_zones,
            'alerts': alerts
        }
    def _generate_alerts(
        self,
        objects: List[Dict],
        obstacles: List[Dict],
        frame_shape: Tuple[int, int, int]
    ) -> List[str]:
        
        alerts = []
        height, width = frame_shape[:2]
        center_x = width // 2
        center_zone = (center_x - width // 10, center_x + width // 10)
        
        for obstacle in obstacles:
            bbox = obstacle['bbox']
            obj_center_x = (bbox[0] + bbox[2]) // 2
            obj_height = bbox[3] - bbox[1]
            
            if center_zone[0] <= obj_center_x <= center_zone[1]:
                if bbox[3] > height * 0.4:
                    alerts.append(f"[ALERT] {obstacle['class_name'].upper()} in path - STOP")
                elif bbox[3] > height * 0.3:
                    alerts.append(f"[WARNING] {obstacle['class_name']} ahead - slow down")
        
        if len(obstacles) > 5:
            alerts.append("[CRITICAL] High obstacle density - proceed with caution")
        
        people = [obj for obj in obstacles if obj['class_name'] == 'person']
        if people:
            alerts.append(f"[INFO] {len(people)} person(s) detected")
        
        return alerts
    
    def _identify_safe_zones(
        self,
        obstacles: List[Dict],
        frame_shape: Tuple[int, int, int]
    ) -> List[Dict]:
        height, width = frame_shape[:2]
        grid_size = 3
        cell_width = width // grid_size
        cell_height = height // grid_size
        
        safe_zones = []
        
        for i in range(grid_size):
            for j in range(grid_size):
                cell = {
                    'x1': j * cell_width,
                    'y1': i * cell_height,
                    'x2': (j + 1) * cell_width,
                    'y2': (i + 1) * cell_height
                }
                
                is_safe = True
                for obstacle in obstacles:
                    if self._rectangles_overlap(cell, obstacle['bbox']):
                        is_safe = False
                        break
                
                if is_safe:
                    safe_zones.append(cell)
        
        return safe_zones
    
    @staticmethod
    def _rectangles_overlap(rect1: Dict, bbox: List[int]) -> bool:
        x1_1, y1_1, x2_1, y2_1 = rect1['x1'], rect1['y1'], rect1['x2'], rect1['y2']
        x1_2, y1_2, x2_2, y2_2 = bbox
        
        return not (x2_1 < x1_2 or x2_2 < x1_1 or y2_1 < y1_2 or y2_2 < y1_1)
    
    def _create_visualization(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        tracked_objects: Optional[List[Dict]],
        scene_info: Optional[Dict],
        fps: float
    ) -> np.ndarray:
        
        vis = frame.copy()
        
        objects_to_draw = tracked_objects if tracked_objects else detections
        for obj in objects_to_draw:
            x1, y1, x2, y2 = obj['bbox']
            
            if obj['class_name'] in {'person', 'forklift'}:
                color = (0, 0, 255)  
                thickness = 3
            else:
                color = (0, 255, 0)  
                thickness = 2
            
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            
            if 'track_id' in obj:
                label = f"ID:{obj['track_id']} {obj['class_name']} {obj['confidence']:.2f}"
            else:
                label = f"{obj['class_name']} {obj['confidence']:.2f}"
            
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0] + 5, y1), color, -1)
            
            cv2.putText(vis, label, (x1 + 2, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if 'trajectory' in obj and len(obj['trajectory']) > 1:
                points = np.array(obj['trajectory'], dtype=np.int32)
                cv2.polylines(vis, [points], False, color, 2)
        
        self._draw_info_panel(vis, fps, scene_info)
        
        return vis
    
    def _draw_info_panel(
        self,
        frame: np.ndarray,
        fps: float,
        scene_info: Optional[Dict]
    ) -> None:
        """Draw information panel on frame."""
        height, width = frame.shape[:2]
        
        panel_height = 200
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        if scene_info:
            y_offset = 90
            
            cv2.putText(frame, f"Objects: {scene_info['total_objects']}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            y_offset += 35
            cv2.putText(frame, f"Obstacles: {scene_info['obstacle_count']}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if scene_info['alerts']:
                y_offset += 40
                for i, alert in enumerate(scene_info['alerts'][:2]):  
                    if '[ALERT]' in alert or '[CRITICAL]' in alert:
                        alert_color = (0, 0, 255)  
                    elif '[WARNING]' in alert:
                        alert_color = (0, 165, 255)  
                    else:
                        alert_color = (255, 255, 255)  
                    
                    alert_text = alert[:45]  
                    cv2.putText(frame, alert_text, (20, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, alert_color, 2)
                    y_offset += 30
    
    def _get_performance_stats(self) -> Dict:
        """Get performance statistics."""
        stats = {}
        for stage, times in self.processing_times.items():
            if times:
                stats[stage] = {
                    'avg_ms': np.mean(times),
                    'min_ms': np.min(times),
                    'max_ms': np.max(times)
                }
        return stats
    
    def get_pipeline_info(self) -> Dict:
        """Get pipeline configuration information."""
        return {
            'tracking_enabled': self.enable_tracking,
            'scene_analysis_enabled': self.enable_scene_analysis,
            'visualization_enabled': self.enable_visualization,
            'max_dimension': self.max_dimension,
            'detector_info': self.detector.get_model_info(),
            'performance': self._get_performance_stats()
        }

if __name__ == "__main__":
    pipeline = VisionPipeline(
        enable_tracking=True,
        enable_scene_analysis=True,
        enable_visualization=True,
        max_dimension=1280
    )
    
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit, 's' to save screenshot")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = pipeline.process_frame(frame, return_visualization=True)
        
        cv2.imshow('Vision Pipeline', results['visualization'])
        
        if results['fps'] > 0 and int(results['fps']) % 30 == 0:
            print(f"\nFPS: {results['fps']:.1f}")
            print(f"Objects: {results['scene_info']['total_objects']}")
            if results['scene_info']['alerts']:
                print(f"Alerts: {results['scene_info']['alerts']}")
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('screenshot.jpg', results['visualization'])
            print("Screenshot saved!")
    
    cap.release()
    cv2.destroyAllWindows()