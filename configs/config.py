"""
Configuration file for Padel Analytics Project
Contains all project-wide configurations and constants
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Model paths
PRETRAINED_MODELS = {
    "yolo11n_pose": MODELS_DIR / "pretrained" / "yolo11n-pose.pt",
    "yolo11m_pose": MODELS_DIR / "pretrained" / "yolo11m-pose.pt", 
    "yolov5l": MODELS_DIR / "pretrained" / "yolov5l.pt",
    "yolov8n": MODELS_DIR / "pretrained" / "yolov8n.pt"
}

CUSTOM_MODELS = {
    "player_pose": MODELS_DIR / "custom_trained" / "best_player_pose_model.pt",
    "ball_detector": MODELS_DIR / "custom_trained" / "best_ball_detector_model.pt",
    "court_keypoints": MODELS_DIR / "custom_trained" / "best_court_keypoints_model.pth"
}

# Dataset configuration
DATASET_CONFIG = {
    "data_yaml": DATA_DIR / "datasets" / "data.yaml",
    "pose_dataset_dir": DATA_DIR / "datasets" / "padel_pose_dataset",
    "raw_videos_dir": DATA_DIR / "raw_videos"
}

# Training parameters
TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 16,
    "image_size": 640,
    "patience": 10,
    "save_period": 10,
    "workers": 8,
    "device": "auto",  # "cuda", "cpu", or "auto"
    "plots": True,
    "val": True
}

# Model inference parameters
INFERENCE_CONFIG = {
    "conf_threshold": 0.5,
    "iou_threshold": 0.45,
    "max_det": 1000,
    "agnostic_nms": False,
    "classes": None,  # Filter by class: [0] for person only
    "retina_masks": False,
    "embed": None
}

# Tracking parameters
TRACKING_CONFIG = {
    "tracker": "bytetrack.yaml",  # or "botsort.yaml"
    "persist": True,
    "max_age": 30,
    "min_hits": 3,
    "iou_threshold": 0.3
}

# Court dimensions (standard padel court in meters)
COURT_DIMENSIONS = {
    "length": 20.0,  # meters
    "width": 10.0,   # meters
    "net_height": 0.88,  # meters
    "wall_height": 3.0,   # meters (back walls)
    "side_wall_height": 3.0,  # meters (side walls)
    "service_box_length": 6.95,  # meters
    "service_box_width": 5.0     # meters
}

# Player analysis parameters
PLAYER_CONFIG = {
    "average_player_height_meters": 1.75,  # Average height for scaling
    "max_players_per_side": 2,
    "min_player_confidence": 0.6,
    "player_proximity_threshold": 50,  # pixels
    "movement_smoothing_window": 5  # frames
}

# Ball detection and tracking parameters
BALL_CONFIG = {
    "min_ball_confidence": 0.3,
    "ball_interpolation_max_gap": 10,  # frames
    "ball_speed_threshold": 5.0,  # m/s for shot detection
    "ball_trajectory_smoothing": 3,  # frames
    "ball_color_hsv_range": {
        "lower": [20, 100, 100],  # Yellow-green range
        "upper": [30, 255, 255]
    }
}

# Mini court visualization parameters
MINI_COURT_CONFIG = {
    "width": 250,
    "height": 500,
    "position": (50, 50),  # (x, y) on output frame
    "background_color": (0, 100, 0),  # Dark green
    "line_color": (255, 255, 255),    # White
    "line_thickness": 2,
    "player_radius": 8,
    "ball_radius": 4,
    "player_colors": [(255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)],  # BGR
    "ball_color": (0, 255, 255)  # Yellow
}

# Video processing parameters
VIDEO_CONFIG = {
    "fps": 30,
    "codec": "mp4v",
    "frame_skip": 1,  # Process every nth frame
    "output_quality": 95,
    "resize_factor": 1.0,  # Scale input frames
    "max_frames": None  # Limit processing (None for all)
}

# Drawing and visualization colors (BGR format)
COLORS = {
    "player_box": (0, 255, 0),     # Green
    "ball_box": (0, 255, 255),     # Yellow
    "trajectory": (255, 0, 255),   # Magenta
    "keypoints": (0, 0, 255),      # Red
    "skeleton": (255, 255, 0),     # Cyan
    "court_lines": (255, 255, 255), # White
    "stats_bg": (0, 0, 0),         # Black
    "stats_text": (255, 255, 255)  # White
}

# Statistics display parameters
STATS_CONFIG = {
    "font_scale": 0.6,
    "font_thickness": 2,
    "box_alpha": 0.7,
    "position_offset": (10, 30),
    "line_spacing": 25,
    "update_interval": 5  # frames
}

# Court keypoints indices (14 keypoints for padel court)
COURT_KEYPOINTS = {
    0: "left_baseline_left",
    1: "left_baseline_right", 
    2: "left_service_line_left",
    3: "left_service_line_right",
    4: "center_service_line_top",
    5: "center_service_line_bottom",
    6: "right_service_line_left",
    7: "right_service_line_right",
    8: "right_baseline_left",
    9: "right_baseline_right",
    10: "net_left",
    11: "net_right",
    12: "left_sideline_top",
    13: "left_sideline_bottom",
    14: "right_sideline_top",
    15: "right_sideline_bottom"
}

# Analysis parameters
ANALYSIS_CONFIG = {
    "shot_detection_velocity_threshold": 2.0,  # m/s
    "stroke_classification_confidence": 0.8,
    "rally_timeout": 3.0,  # seconds
    "shot_angle_threshold": 45,  # degrees
    "player_coverage_grid_size": 20,  # cm squares
    "heatmap_blur_radius": 15
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": OUTPUTS_DIR / "logs" / "padel_analytics.log",
    "max_bytes": 10485760,  # 10MB
    "backup_count": 5
}

# Export formats for deployment
EXPORT_FORMATS = [
    "onnx",      # ONNX for cross-platform inference
    "engine",    # TensorRT for NVIDIA GPUs
    "coreml",    # CoreML for Apple devices
    "torchscript" # TorchScript for PyTorch deployment
]

def ensure_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        DATA_DIR / "raw_videos",
        DATA_DIR / "datasets" / "padel_pose_dataset",
        MODELS_DIR / "pretrained",
        MODELS_DIR / "custom_trained", 
        OUTPUTS_DIR / "processed_videos",
        OUTPUTS_DIR / "visualizations" / "training_plots",
        OUTPUTS_DIR / "visualizations" / "analytics_dashboard",
        OUTPUTS_DIR / "tracker_stubs",
        OUTPUTS_DIR / "logs"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Configuration loaded successfully")