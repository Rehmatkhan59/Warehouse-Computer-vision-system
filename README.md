#  Warehouse Vision System

 Real-time object detection and tracking for warehouse automation using YOLOv8

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

An intelligent computer vision system that detects and tracks objects in real-time, designed for warehouse environments. Features multi-object tracking, scene analysis and collision detection.

**Key Features:**
- Real-time object detection (30+ FPS)
- Multi-object tracking with persistent IDs
- Smart scene analysis and alerts
- REST API for easy integration
- GPU acceleration support

## Demo

https://github.com/user-attachments/assets/your-demo-video.mp4

## Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/warehouse-vision-system.git
cd warehouse-vision-system

# Install dependencies
pip install -r requirements.txt

# Run with webcam
python main.py --source 0

# Process video
python main.py --source video.mp4 --output result.mp4
```

## Usage

### Python API

```python
from src.vision.pipeline import VisionPipeline
import cv2

# Initialize
pipeline = VisionPipeline(enable_tracking=True)

# Process frame
frame = cv2.imread("warehouse.jpg")
results = pipeline.process_frame(frame)

print(f"Detected {len(results['detections'])} objects")
```

### REST API

```bash
# Start server
uvicorn src.api.main:app --reload

# Detect objects
curl -X POST "http://localhost:8000/api/v1/detect" \
     -F "file=@image.jpg"
```

## Architecture

```
Input → Preprocessing → Detection (YOLOv8) → Tracking → Scene Analysis → Output
```

## Configuration

Edit `config/settings.py`:

```python
MODEL_PATH = "models/yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.5
DEVICE = "cuda"  # or "cpu"
IMAGE_SIZE = 640
```

## Command Line Options

```bash
python main.py --help

Options:
  --source        Video source (0 for webcam, path for video)
  --output        Output video path (optional)
  --no-display    Run without GUI
  --tracking      Enable object tracking
  --save-detections  Save results to JSON
```

## Project Structure

```
warehouse-vision-system/
├── src/
│   ├── vision/          # Detection & tracking
│   ├── api/             # REST API
│   └── utils/           # Utilities
├── config/              # Configuration
├── models/              # Trained models
├── main.py              # Entry point
└── requirements.txt
```

## Requirements

```txt
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
fastapi>=0.104.0
uvicorn>=0.24.0
torch>=2.0.0
```

## Training Custom Model

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='dataset.yaml',
    epochs=100,
    imgsz=640
)
```

## Docker

```bash
docker build -t warehouse-vision .
docker run -p 8000:8000 warehouse-vision
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/detect` | POST | Detect objects in image |
| `/api/v1/process` | POST | Full pipeline processing |
| `/health` | GET | Health check |

## License

MIT License - see [LICENSE](LICENSE)

## Contact

**LinkedIn:** [Your Profile](https://linkedin.com/in/yourprofile)  
**Email:** your.email@example.com  
**Portfolio:** [yourportfolio.com](https://yourportfolio.com)

---

⭐ Star this repo if you find it helpful!