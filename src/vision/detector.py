"""
This module handles real-time object detection using YOLO.
It processes images/video frames and returns detected objects with bounding boxes.
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO
import torch
from config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ObjectDetector:
    
    def __init__(
        self, 
        model_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        device: Optional[str] = None,
        img_size: int = 640  
    ):
        self.model_path = model_path or str(settings.MODEL_PATH)
        self.confidence_threshold = confidence_threshold or settings.CONFIDENCE_THRESHOLD
        self.device = device or settings.DEVICE
        self.img_size = img_size
        
        logger.info(f"Initializing ObjectDetector with model: {self.model_path}")
        logger.info(f"Confidence threshold: {self.confidence_threshold}")
        logger.info(f"Device: {self.device}")
        
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info("Warming up model...")
            dummy_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            _ = self.model(dummy_img, verbose=False)
            
            logger.info(f"Model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        self.class_names = self.model.names
        logger.info(f"Loaded {len(self.class_names)} classes: {list(self.class_names.values())[:10]}...")
    
    def detect(
        self, 
        image: np.ndarray,
        return_annotated: bool = False
    ) -> List[Dict]:
        
        try:
            results = self.model(
                image,
                conf=self.confidence_threshold,
                iou=settings.IOU_THRESHOLD,
                imgsz=self.img_size,  
                verbose=False,
                half=False  
            )
           
            detections = self._parse_results(results[0])
            
            if len(detections) > 0:
                logger.debug(f"Detected {len(detections)} objects: {[d['class_name'] for d in detections]}")
            
            if return_annotated:
                annotated = results[0].plot()
                return detections, annotated
            
            return detections
            
        except Exception as e:
            logger.error(f"Detection failed: {e}", exc_info=True)
            return []
    
    def detect_batch(
        self, 
        images: List[np.ndarray]
    ) -> List[List[Dict]]:
        """Detect objects in multiple images."""
        try:
            results = self.model(
                images,
                conf=self.confidence_threshold,
                iou=settings.IOU_THRESHOLD,
                imgsz=self.img_size,
                verbose=False
            )
            
            all_detections = [
                self._parse_results(result) 
                for result in results
            ]
            
            logger.debug(f"Batch processed {len(images)} images")
            return all_detections
            
        except Exception as e:
            logger.error(f"Batch detection failed: {e}")
            return [[] for _ in images]
    
    def _parse_results(self, result) -> List[Dict]:
        """Parse YOLO results into detection dictionaries."""
        detections = []
        
        if result.boxes is None or len(result.boxes) == 0:
            return detections
        
        boxes = result.boxes
        for box in boxes:
            
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.class_names[class_id]
            
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = height / width if width > 0 else 0
            
            detection = {
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': confidence,
                'class_id': class_id,
                'class_name': class_name,
                'center': self._get_bbox_center([x1, y1, x2, y2]),
                'width': int(width),
                'height': int(height),
                'area': int(area),
                'aspect_ratio': aspect_ratio
            }
            
            detections.append(detection)
        
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    @staticmethod
    def _get_bbox_center(bbox: List[float]) -> Tuple[float, float]:
        """Calculate bounding box center."""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return (center_x, center_y)
    
    def draw_detections(
        self, 
        image: np.ndarray,
        detections: List[Dict],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        show_confidence: bool = True,
        show_class: bool = True
    ) -> np.ndarray:
        """Draw detections on image with bounding boxes and labels."""
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            
            
            if det['class_name'] in {'person', 'forklift', 'vehicle'}:
                box_color = (0, 0, 255)  
            else:
                box_color = color
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)
            

            label_parts = []
            if show_class:
                label_parts.append(det['class_name'])
            if show_confidence:
                label_parts.append(f"{det['confidence']:.2f}")
            label = " ".join(label_parts)
            
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                annotated,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0] + 5, y1),
                box_color,
                -1
            )
            
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return annotated
    
    def filter_detections(
        self,
        detections: List[Dict],
        min_confidence: Optional[float] = None,
        classes: Optional[List[str]] = None,
        min_area: Optional[int] = None
    ) -> List[Dict]:
        """Filter detections based on criteria."""
        filtered = detections.copy()
        
        if min_confidence is not None:
            filtered = [d for d in filtered if d['confidence'] >= min_confidence]
        
        if classes is not None:
            filtered = [d for d in filtered if d['class_name'] in classes]
        
        if min_area is not None:
            filtered = [d for d in filtered if d['area'] >= min_area]
        
        return filtered
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            'model_path': self.model_path,
            'device': self.device,
            'class_names': list(self.class_names.values()),
            'num_classes': len(self.class_names),
            'confidence_threshold': self.confidence_threshold,
            'img_size': self.img_size,
            'model_type': 'YOLO'
        }

if __name__ == "__main__":
    detector = ObjectDetector()
    
    print(f"Model info: {detector.get_model_info()}") 
    cap = cv2.VideoCapture(0)
    
    print("\nTesting detector with webcam...")
    print("Press 'q' to quit, 's' to save screenshot")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        detections = detector.detect(frame)
        annotated = detector.draw_detections(frame, detections)
        
        cv2.imshow('Detection Test', annotated)
        if frame_count % 30 == 0 and detections:
            print(f"\nFrame {frame_count}:")
            for det in detections:
                print(f"  {det['class_name']}: conf={det['confidence']:.2f}, "
                      f"size={det['width']}x{det['height']}, "
                      f"bbox={det['bbox']}")
        
        frame_count += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('detection_test.jpg', annotated)
            print("Screenshot saved!")
    
    cap.release()
    cv2.destroyAllWindows()