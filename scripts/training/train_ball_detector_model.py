"""
Train YOLO object detection model for padel ball detection
Fine-tunes pre-trained YOLO model specifically for fast-moving ball detection
"""

import sys
import torch
from pathlib import Path
import yaml
import logging
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import (
    DATASET_CONFIG, TRAINING_CONFIG, PRETRAINED_MODELS,
    CUSTOM_MODELS, OUTPUTS_DIR, LOGGING_CONFIG, BALL_CONFIG
)

try:
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
except ImportError:
    print("Error: ultralytics not installed. Install with: pip install ultralytics")
    sys.exit(1)

def setup_logging():
    """Setup logging configuration"""
    log_dir = OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"ball_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG["level"]),
        format=LOGGING_CONFIG["format"],
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def create_ball_dataset_config(base_config_path, output_path):
    """
    Create specialized dataset config for ball detection
    
    Args:
        base_config_path (Path): Path to base dataset config
        output_path (Path): Output path for ball-specific config
        
    Returns:
        dict: Ball dataset configuration
    """
    logger = logging.getLogger(__name__)
    
    # Load base configuration
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    
    # Modify for ball detection
    ball_config = base_config.copy()
    
    # Ball detection specific settings
    ball_config.update({
        'nc': 1,  # Only ball class
        'names': {0: 'ball'},
        # Remove pose-specific configurations
        'kpt_shape': None,
        'skeleton': None,
        'keypoint_names': None
    })
    
    # Clean up None values
    ball_config = {k: v for k, v in ball_config.items() if v is not None}
    
    # Save ball-specific config
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(ball_config, f, default_flow_style=False)
    
    logger.info(f"Ball dataset config created: {output_path}")
    return ball_config

def setup_ball_model(model_name="yolov8n", pretrained=True):
    """
    Setup YOLO model optimized for ball detection
    
    Args:
        model_name (str): Model name (yolov8n, yolov8s, yolov5l, etc.)
        pretrained (bool): Use pretrained weights
        
    Returns:
        YOLO: Initialized YOLO model
    """
    logger = logging.getLogger(__name__)
    
    # For ball detection, smaller/faster models often work better
    # due to the small size and fast movement of balls
    recommended_models = {
        "yolov8n": "Fast and lightweight",
        "yolov8s": "Balanced speed/accuracy", 
        "yolov5l": "Higher accuracy for small objects",
        "yolov8m": "Better accuracy, slower"
    }
    
    if model_name in recommended_models:
        logger.info(f"Using {model_name}: {recommended_models[model_name]}")
    
    if pretrained:
        if model_name in PRETRAINED_MODELS:
            model_path = PRETRAINED_MODELS[model_name]
            if not model_path.exists():
                logger.info(f"Downloading pretrained model: {model_name}")
                model = YOLO(model_name)
            else:
                model = YOLO(str(model_path))
        else:
            logger.info(f"Loading model: {model_name}")
            model = YOLO(model_name)
    else:
        model = YOLO(model_name)
    
    logger.info(f"Ball detection model loaded: {model.model}")
    return model

def configure_ball_training_parameters():
    """
    Configure training parameters optimized for ball detection
    
    Returns:
        dict: Training parameters
    """
    logger = logging.getLogger(__name__)
    
    params = TRAINING_CONFIG.copy()
    
    # Ball-specific optimizations
    ball_optimizations = {
        # Higher image resolution for small object detection
        'image_size': 640,  # or 832 for better small object detection
        
        # Adjusted batch size for ball detection
        'batch_size': max(16, params['batch_size']),
        
        # More epochs often needed for small object detection
        'epochs': max(100, params['epochs']),
        
        # Higher patience for convergence
        'patience': 15,
    }
    
    params.update(ball_optimizations)
    
    # Auto-detect device
    if params['device'] == 'auto':
        if torch.cuda.is_available():
            params['device'] = 0
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            params['device'] = 'cpu'
            params['batch_size'] = max(4, params['batch_size'] // 4)
            logger.info("Using CPU with reduced batch size")
    
    logger.info(f"Ball training parameters: {params}")
    return params

def train_ball_model(data_yaml_path, model_name="yolov8n", **kwargs):
    """
    Train YOLO model for ball detection
    
    Args:
        data_yaml_path (Path): Path to ball dataset configuration
        model_name (str): Model name or path
        **kwargs: Additional training parameters
    """
    logger = logging.getLogger(__name__)
    
    logger.info("=== Starting Ball Detection Model Training ===")
    
    # Setup model
    model = setup_ball_model(model_name, pretrained=True)
    
    # Configure training parameters
    train_params = configure_ball_training_parameters()
    train_params.update(kwargs)
    
    # Ball detection specific training arguments
    train_args = {
        'data': str(data_yaml_path),
        'epochs': train_params['epochs'],
        'batch': train_params['batch_size'], 
        'imgsz': train_params['image_size'],
        'device': train_params['device'],
        'workers': train_params['workers'],
        'patience': train_params['patience'],
        'save_period': train_params['save_period'],
        'plots': train_params['plots'],
        'val': train_params['val'],
        'project': str(OUTPUTS_DIR / "training_runs"),
        'name': f"ball_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.1,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        
        # Loss weights optimized for small object detection
        'box': 7.5,      # Box loss weight
        'cls': 0.5,      # Classification loss weight
        'dfl': 1.5,      # DFL loss weight
        
        # Data augmentation optimized for ball detection
        'hsv_h': 0.015,   # Hue augmentation
        'hsv_s': 0.7,     # Saturation augmentation
        'hsv_v': 0.4,     # Value augmentation
        'degrees': 5.0,   # Rotation augmentation
        'translate': 0.1, # Translation augmentation
        'scale': 0.9,     # Scale augmentation (less aggressive for small objects)
        'shear': 0.0,     # No shear for round objects
        'perspective': 0.0, # No perspective for small objects
        'flipud': 0.0,    # No vertical flip
        'fliplr': 0.5,    # Horizontal flip
        'mosaic': 1.0,    # Mosaic augmentation
        'mixup': 0.1,     # Light MixUp for small objects
        'copy_paste': 0.1, # Copy-paste augmentation
        
        # Small object detection optimizations
        'anchor_t': 4.0,  # Anchor threshold
        'cls_pw': 1.0,    # Class BCELoss positive weight
        'obj_pw': 1.0,    # Object BCELoss positive weight
        'iou_t': 0.20,    # IoU training threshold
        'fl_gamma': 0.0,  # Focal loss gamma
        
        # NMS settings for ball detection
        'conf': 0.001,    # Confidence threshold for NMS
        'iou': 0.6,       # IoU threshold for NMS
    }
    
    logger.info(f"Training arguments: {train_args}")
    
    # Start training
    logger.info("Starting ball detection training...")
    try:
        results = model.train(**train_args)
        
        # Save custom model
        best_model_path = CUSTOM_MODELS["ball_detector"]
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Copy best model
        if hasattr(results, 'best'):
            import shutil
            shutil.copy2(results.best, best_model_path)
            logger.info(f"Best ball detection model saved to: {best_model_path}")
        
        logger.info("=== Ball Detection Training Completed Successfully ===")
        return results
        
    except Exception as e:
        logger.error(f"Ball detection training failed: {str(e)}")
        raise

def test_ball_detection(model_path, test_image_dir):
    """
    Test trained ball detection model on sample images
    
    Args:
        model_path (Path): Path to trained model
        test_image_dir (Path): Directory containing test images
    """
    logger = logging.getLogger(__name__)
    
    logger.info("=== Testing Ball Detection Model ===")
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return
    
    try:
        model = YOLO(str(model_path))
        
        # Test on sample images
        if test_image_dir.exists():
            test_images = list(test_image_dir.glob("*.jpg")) + list(test_image_dir.glob("*.png"))
            
            if test_images:
                logger.info(f"Testing on {len(test_images)} images")
                
                results = model.predict(
                    source=str(test_image_dir),
                    conf=BALL_CONFIG["min_ball_confidence"],
                    iou=0.45,
                    imgsz=640,
                    save=True,
                    save_txt=True,
                    project=str(OUTPUTS_DIR / "test_runs"),
                    name=f"ball_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                
                logger.info("Test results saved")
            else:
                logger.warning("No test images found")
        else:
            logger.warning(f"Test directory not found: {test_image_dir}")
            
    except Exception as e:
        logger.error(f"Ball detection testing failed: {str(e)}")

def create_ball_training_tips():
    """Print tips for ball detection training"""
    logger = logging.getLogger(__name__)
    
    tips = """
    === Ball Detection Training Tips ===
    
    1. Dataset Requirements:
       - High-quality, diverse ball annotations
       - Various lighting conditions and ball colors
       - Different ball positions (court, in air, near players)
       - Motion blur examples for fast-moving balls
    
    2. Model Selection:
       - YOLOv8n/s: Fast inference, good for real-time
       - YOLOv5l: Better accuracy for small objects
       - YOLOv8m/l: Higher accuracy, slower inference
    
    3. Training Optimizations:
       - Use higher resolution (640+ pixels)
       - More epochs (100+) for convergence
       - Conservative data augmentation for small objects
       - Monitor small object mAP specifically
    
    4. Post-processing:
       - Lower confidence threshold (0.1-0.3)
       - Temporal smoothing for video sequences
       - Interpolation for missing detections
       - Trajectory-based filtering
    
    5. Common Issues:
       - False positives: Adjust confidence threshold
       - Missing fast balls: Increase training epochs
       - Inconsistent detections: Add more diverse data
    """
    
    logger.info(tips)

def main():
    """Main ball detection training function"""
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Configuration
        base_data_yaml = DATASET_CONFIG["data_yaml"]
        ball_data_yaml = OUTPUTS_DIR / "configs" / "ball_data.yaml"
        model_name = "yolov8n"  # Fast model for ball detection
        
        # Print training tips
        create_ball_training_tips()
        
        # Create ball-specific dataset config
        if base_data_yaml.exists():
            ball_config = create_ball_dataset_config(base_data_yaml, ball_data_yaml)
        else:
            logger.error(f"Base dataset config not found: {base_data_yaml}")
            logger.info("Please run data preparation scripts first")
            return False
        
        # Custom training parameters
        custom_params = {
            # 'epochs': 150,  # More epochs for small object detection
            # 'batch': 16,
            # 'imgsz': 640,
        }
        
        logger.info(f"Starting ball detection training")
        logger.info(f"Model: {model_name}")
        logger.info(f"Data config: {ball_data_yaml}")
        
        # Train model
        results = train_ball_model(
            data_yaml_path=ball_data_yaml,
            model_name=model_name,
            **custom_params
        )
        
        # Test trained model
        best_model = CUSTOM_MODELS["ball_detector"]
        if best_model.exists():
            test_dir = DATASET_CONFIG["pose_dataset_dir"] / "test" / "images"
            test_ball_detection(best_model, test_dir)
        
        logger.info("=== Ball Detection Training Pipeline Completed ===")
        logger.info(f"Best model saved at: {best_model}")
        logger.info("Next steps:")
        logger.info("1. Review training plots and metrics")
        logger.info("2. Test on video sequences")
        logger.info("3. Implement ball tracking and interpolation")
        logger.info("4. Tune confidence thresholds for your use case")
        
        return True
        
    except Exception as e:
        logger.error(f"Ball detection training pipeline failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)