# Padel Stroke Video Analysis

A comprehensive AI-powered system for analyzing padel gameplay through computer vision, featuring player tracking, ball detection, pose estimation, and sport-scientific insights.

## 🎯 Overview

This project provides an end-to-end solution for padel video analysis using state-of-the-art deep learning models:

- **Player Detection & Tracking**: YOLOv11 pose estimation with multi-object tracking
- **Ball Detection**: Custom-trained YOLO models optimized for fast-moving ball detection
- **Court Analysis**: CNN-based court keypoint detection for spatial understanding
- **Sport Analytics**: Movement analysis, shot detection, and performance metrics

## 🏗️ Project Structure

```
padel_analytics_project/
├── data/                          # Dataset and raw videos
│   ├── raw_videos/
│   └── datasets/
│       └── padel_pose_dataset/
├── models/                        # Trained models
│   ├── pretrained/
│   └── custom_trained/
├── scripts/                       # Main codebase
│   ├── data_preparation/          # Dataset preparation
│   ├── training/                  # Model training
│   ├── inference/                 # Video processing
│   ├── analysis/                  # Analytics and insights
│   ├── utils/                     # Utility functions
│   └── main.py                    # Main pipeline
├── outputs/                       # Results and visualizations
├── configs/                       # Configuration files
├── docs/                          # Documentation
└── environment/                   # Environment setup
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM
- 10GB+ storage space

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd padel-stroke-video-analysis
```

2. **Install dependencies**
```bash
pip install -r environment/requirements.txt
```

3. **Configure the project**
```bash
python configs/config.py  # Creates necessary directories
```

### Basic Usage

1. **Prepare your dataset**
```bash
python scripts/data_preparation/01_download_and_unzip_dataset.py
python scripts/data_preparation/02_create_yolo_dataset_config.py
```

2. **Train models (optional - pre-trained models available)**
```bash
python scripts/training/train_player_pose_model.py
python scripts/training/train_ball_detector_model.py
```

3. **Analyze a video**
```bash
python scripts/main.py path/to/your/padel_video.mp4
```

4. **View results**
- Processed videos: `outputs/processed_videos/`
- Analysis results: `outputs/analysis_results/`
- Statistics: `outputs/final_results/`

## 📊 Features

### Core Capabilities

- **Real-time Processing**: Live video analysis with webcam support
- **Batch Processing**: Efficient processing of recorded videos
- **Multi-Player Tracking**: Simultaneous tracking of up to 4 players
- **Ball Trajectory**: Advanced ball tracking with interpolation
- **Court Mapping**: Automatic court keypoint detection

### Analytics Dashboard

- **Player Movement**: Speed, coverage area, activity levels
- **Shot Analysis**: Ball hit detection, shot classification
- **Mini-Court Visualization**: Top-down court view with player positions
- **Performance Metrics**: Comprehensive statistics and insights

### Export Options

- **Video Output**: Annotated videos with overlays
- **JSON Reports**: Detailed analysis results
- **Model Export**: ONNX, TensorRT, CoreML formats for deployment

## 🎮 Usage Examples

### Process a Single Video
```python
from scripts.main import PadelAnalysisPipeline

pipeline = PadelAnalysisPipeline("my_padel_video.mp4")
results = pipeline.run_complete_pipeline()
```

### Real-time Analysis
```python
from scripts.inference.real_time_inference import RealTimePadelAnalyzer

analyzer = RealTimePadelAnalyzer(webcam_index=0)
analyzer.run()
```

### Custom Analysis
```python
from scripts.inference.batch_inference_and_tracking import VideoProcessor

processor = VideoProcessor()
results = processor.process_video("video.mp4")
```

## 🔧 Configuration

### Main Configuration (`configs/config.py`)

Key parameters you can adjust:

- **Training**: Epochs, batch size, learning rates
- **Inference**: Confidence thresholds, image sizes
- **Analysis**: Speed calculation, shot detection sensitivity
- **Visualization**: Colors, mini-court settings

### Dataset Configuration (`data/datasets/data.yaml`)

YOLO dataset configuration:
- Training/validation paths
- Class definitions
- Keypoint specifications

## 🏋️ Training Your Own Models

### 1. Player Pose Model
```bash
python scripts/training/train_player_pose_model.py
```

**Requirements**:
- Annotated padel images with pose keypoints
- Minimum 1000 images recommended
- COCO format with custom padel keypoints

### 2. Ball Detection Model
```bash
python scripts/training/train_ball_detector_model.py
```

**Requirements**:
- Images with ball annotations
- Various lighting conditions
- Motion blur examples

### 3. Court Keypoint Model
```bash
python scripts/training/train_court_keypoints_model.py
```

**Requirements**:
- Court images with 14 keypoint annotations
- Different camera angles
- Various court conditions

## 📈 Performance Optimization

### Hardware Recommendations

**For Training**:
- GPU: RTX 3080+ or equivalent
- RAM: 16GB+
- Storage: SSD recommended

**For Inference**:
- GPU: GTX 1060+ or equivalent
- RAM: 8GB+
- For real-time: 30+ FPS capability

### Speed Optimization

1. **Reduce Image Size**: Use 416px instead of 640px
2. **Skip Frames**: Process every 2nd or 3rd frame
3. **Model Selection**: Use smaller models (YOLOv8n vs YOLOv8l)
4. **Batch Processing**: Process multiple frames together

## 🔍 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch size in configs/config.py
TRAINING_CONFIG["batch_size"] = 8
```

**2. Video Loading Errors**
```bash
# Install additional codecs
pip install opencv-python-headless
```

**3. Model Not Found**
```bash
# Download pre-trained models
python scripts/training/train_player_pose_model.py --download-only
```

### Performance Issues

**Slow Processing**:
- Check GPU utilization with `nvidia-smi`
- Reduce image resolution
- Enable frame skipping

**Poor Detection Results**:
- Adjust confidence thresholds
- Retrain with domain-specific data
- Improve lighting conditions

## 🤖 Model Details

### Player Pose Model (YOLOv11-pose)
- **Input**: 640x640 RGB images
- **Output**: Player bounding boxes + 20 keypoints
- **Classes**: Person
- **Performance**: ~30 FPS on RTX 3080

### Ball Detection Model (YOLOv8n)
- **Input**: 640x640 RGB images  
- **Output**: Ball bounding boxes
- **Classes**: Ball
- **Performance**: ~45 FPS on RTX 3080

### Court Keypoint Model (ResNet50)
- **Input**: 224x224 RGB images
- **Output**: 14 court keypoints
- **Format**: (x, y) coordinates
- **Performance**: Single frame processing

## 📊 Output Formats

### Analysis Results
```json
{
  "player_movement": {
    "track_id": {
      "average_speed": 15.2,
      "activity_level": "Active",
      "coverage_area": 1250.5
    }
  },
  "shot_analysis": {
    "total_shots": 24,
    "average_speed": 45.3,
    "hit_locations": [...]
  }
}
```

### Video Annotations
- Player bounding boxes with IDs
- Ball trajectory trails
- Mini-court overlay
- Statistics display

## 🌟 Advanced Features

### Custom Analytics
Extend the analysis by adding custom metrics:

```python
def custom_analysis(player_data, ball_data):
    # Your custom analysis logic
    return analysis_results
```

### Integration APIs
REST API endpoints for integration:

```python
from flask import Flask
app = Flask(__name__)

@app.route('/analyze', methods=['POST'])
def analyze_video():
    # Process uploaded video
    return results
```

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Development Setup
```bash
pip install -r environment/requirements-dev.txt
pre-commit install
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Ultralytics YOLO**: State-of-the-art object detection
- **PyTorch**: Deep learning framework
- **OpenCV**: Computer vision library
- **Padel Community**: Dataset and domain expertise

## 📞 Support

- **Issues**: GitHub Issues page
- **Documentation**: `docs/` directory
- **Email**: [your-email@domain.com]

## 🗺️ Roadmap

### Version 1.1 (Coming Soon)
- [ ] Stroke classification (forehand, backhand, volley)
- [ ] Player statistics comparison
- [ ] Heat map visualizations
- [ ] Export to sports analysis platforms

### Version 1.2 (Future)
- [ ] 3D trajectory analysis
- [ ] Real-time coaching feedback
- [ ] Mobile app integration
- [ ] Cloud processing support

---

**Happy analyzing! 🎾**