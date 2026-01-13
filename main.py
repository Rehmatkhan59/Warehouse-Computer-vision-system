"""
This script demonstrates the complete vision pipeline with real-time
video processing from webcam or video file.
"""

import cv2
import argparse
import sys
import os

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from pathlib import Path

from src.vision.pipeline import VisionPipeline
from src.utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Warehouse Vision System - Real-time Object Detection and Tracking'
    )
    
    parser.add_argument(
        '--source',
        type=str,
        default='0',
        help='Video source: webcam ID (0, 1, ...) or video file path'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output video file path (optional)'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Run without display (headless mode)'
    )
    
    parser.add_argument(
        '--tracking',
        action='store_true',
        default=True,
        help='Enable object tracking'
    )
    
    parser.add_argument(
        '--fps-limit',
        type=int,
        default=30,
        help='Maximum FPS for processing'
    )
    
    parser.add_argument(
        '--save-detections',
        action='store_true',
        help='Save detection results to JSON file'
    )
    
    return parser.parse_args()

def get_video_source(source: str):
    
    try:
        source = int(source)
        logger.info(f"Opening webcam {source}")
    except ValueError:
        logger.info(f"Opening video file: {source}")
        if not Path(source).exists():
            logger.error(f"Video file not found: {source}")
            sys.exit(1)
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        logger.error(f"Failed to open video source: {source}")
        sys.exit(1)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    logger.info(f"Video source opened: {width}x{height} @ {fps} FPS")
    
    return cap


def create_video_writer(output_path: str, width: int, height: int, fps: int):
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        logger.error(f"Failed to create video writer: {output_path}")
        return None
    
    logger.info(f"Video writer created: {output_path}")
    return writer


def main():
    args = parse_arguments()
    
    logger.info("=" * 60)
    logger.info(" Warehouse Vision System Starting...")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  - Source: {args.source}")
    logger.info(f"  - Tracking: {'Enabled' if args.tracking else 'Disabled'}")
    logger.info(f"  - Display: {'Disabled' if args.no_display else 'Enabled'}")
    logger.info(f"  - Output: {args.output or 'None'}")
    logger.info("=" * 60)
    
    cap = get_video_source(args.source)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = args.fps_limit
    
    writer = None
    if args.output:
        writer = create_video_writer(args.output, width, height, fps)
    
    logger.info("Initializing vision pipeline...")
    pipeline = VisionPipeline(
        enable_tracking=args.tracking,
        enable_scene_analysis=True,
        enable_visualization=not args.no_display
    )
    
    info = pipeline.get_pipeline_info()
    logger.info(f"Pipeline configuration: {info}")
    
    frame_count = 0
    detection_log = [] if args.save_detections else None
    
    logger.info("\n Processing started! Press 'q' to quit, 's' to screenshot\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video stream")
                break
            
            results = pipeline.process_frame(
                frame,
                return_visualization=(not args.no_display or writer is not None)
            )
            print(f"\n=== Frame {frame_count} ===")
            for det in results['detections']:
                x1, y1, x2, y2 = det['bbox']
                width = x2 - x1
                height = y2 - y1
                aspect = height / width if width > 0 else 0
                print(f"  {det['class_name']}: confidence={det['confidence']:.2f}, "
                f"bbox=({x1},{y1},{x2},{y2}), "
                f"size={width:.0f}x{height:.0f}, "
                f"aspect={aspect:.2f}")
            
            frame_count += 1
            
            if args.save_detections:
                detection_log.append({
                    'frame': frame_count,
                    'detections': results['detections'],
                    'scene_info': results['scene_info']
                })
            
            if not args.no_display:
                cv2.imshow('Warehouse Vision System', results['visualization'])
            
            if writer:
                writer.write(results['visualization'])
            
            if frame_count % 30 == 0:
                fps_current = results['fps']
                total_objects = results['scene_info']['total_objects']
                logger.info(
                    f"Frame {frame_count} | "
                    f"FPS: {fps_current:.1f} | "
                    f"Objects: {total_objects} | "
                    f"Processing: {results['processing_time_ms']:.1f}ms"
                )
                
                if results['scene_info']['alerts']:
                    for alert in results['scene_info']['alerts']:
                        logger.warning(f"  {alert}")
            
            if not args.no_display:
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    logger.info("Quit requested by user")
                    break
                elif key == ord('s'):
                    screenshot_path = f"screenshot_{frame_count}.jpg"
                    cv2.imwrite(screenshot_path, results['visualization'])
                    logger.info(f"Screenshot saved: {screenshot_path}")
                elif key == ord('p'):
                    # Pause
                    logger.info("Paused. Press any key to continue...")
                    cv2.waitKey(0)
    
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    
    except Exception as e:
        logger.error(f"Error during processing: {e}", exc_info=True)
    
    finally:
        logger.info("\n" + "=" * 60)
        logger.info(" Final Statistics:")
        logger.info(f"  - Total frames processed: {frame_count}")
        logger.info(f"  - Average FPS: {pipeline.fps_counter.get_fps():.1f}")
        
        perf_stats = pipeline._get_performance_stats()
        if 'total' in perf_stats:
            logger.info(f"  - Average processing time: {perf_stats['total']['avg_ms']:.1f}ms")
        
        logger.info("=" * 60)
        
        if args.save_detections and detection_log:
            import json
            log_path = "detection_log.json"
            with open(log_path, 'w') as f:
                json.dump(detection_log, f, indent=2)
            logger.info(f"Detection log saved: {log_path}")
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        logger.info(" Warehouse Vision System stopped ")


if __name__ == "__main__":
    main()