"""
Train YOLO pose estimation model for padel player detection and pose estimation
Fine-tunes pre-trained YOLO11 pose model on custom padel dataset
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
    CUSTOM_MODELS, OUTPUTS_DIR, LOGGING_CONFIG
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
    
    log_file = log_dir / f"pose_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG["level"]),
        format=LOGGING_CONFIG["format"],
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def validate_dataset_config(data_yaml_path):
    """
    Validate dataset configuration file
    
    Args:
        data_yaml_path (Path): Path to data.yaml file
        
    Returns:
        dict: Dataset configuration
    """
    logger = logging.getLogger(__name__)
    
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml_path}")
    
    with open(data_yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Validate required keys
    required_keys = ['path', 'train', 'val', 'nc', 'names']
    missing_keys = [key for key in required_keys if key not in config]
    
    if missing_keys:
        raise ValueError(f"Missing required keys in data.yaml: {missing_keys}")
    
    # Validate paths exist
    dataset_path = Path(config['path'])
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    
    train_path = dataset_path / config['train']
    val_path = dataset_path / config['val']
    
    if not train_path.exists():
        raise FileNotFoundError(f"Training images path does not exist: {train_path}")
    
    if not val_path.exists():
        raise FileNotFoundError(f"Validation images path does not exist: {val_path}")
    
    # Count images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    train_images = sum(len(list(train_path.glob(ext))) for ext in image_extensions)
    val_images = sum(len(list(val_path.glob(ext))) for ext in image_extensions)
    
    logger.info(f"Dataset validation passed:")
    logger.info(f"  Training images: {train_images}")
    logger.info(f"  Validation images: {val_images}")
    logger.info(f"  Classes: {config['nc']}")
    
    if train_images == 0:
        raise ValueError("No training images found")
    
    if val_images == 0:
        logger.warning("No validation images found")
    
    return config

def setup_model(model_name="yolo11n-pose", pretrained=True):
    """
    Setup YOLO pose model
    
    Args:
        model_name (str): Model name/path
        pretrained (bool): Use pretrained weights
        
    Returns:
        YOLO: Initialized YOLO model
    """
    logger = logging.getLogger(__name__)
    
    if pretrained:
        # Use pre-trained model
        if model_name in PRETRAINED_MODELS:
            model_path = PRETRAINED_MODELS[model_name]
            if not model_path.exists():
                logger.info(f"Pretrained model not found locally, downloading: {model_name}")
                model = YOLO(model_name)  # Will download automatically
            else:
                model = YOLO(str(model_path))
        else:
            logger.info(f"Loading model: {model_name}")
            model = YOLO(model_name)
    else:
        # Create model from scratch
        logger.info(f"Creating model from scratch: {model_name}")
        model = YOLO(model_name)
    
    logger.info(f"Model loaded successfully: {model.model}")
    return model

def configure_training_parameters():
    """
    Configure training parameters based on dataset size and hardware
    
    Returns:
        dict: Training parameters
    """
    logger = logging.getLogger(__name__)
    
    # Base parameters from config
    params = TRAINING_CONFIG.copy()
    
    # Auto-detect device if set to 'auto'
    if params['device'] == 'auto':
        if torch.cuda.is_available():
            params['device'] = 0  # Use first GPU
            logger.info(f"CUDA available. Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            params['device'] = 'cpu'
            logger.info("CUDA not available. Using CPU")
            # Reduce batch size for CPU
            params['batch_size'] = max(4, params['batch_size'] // 4)
    
    # Adjust parameters based on available memory
    if params['device'] != 'cpu':
        gpu_memory = torch.cuda.get_device_properties(0).total_memory // 1024**3  # GB
        logger.info(f"GPU memory: {gpu_memory} GB")
        
        if gpu_memory < 8:
            params['batch_size'] = min(8, params['batch_size'])
            params['image_size'] = 416
            logger.info("Adjusted parameters for low GPU memory")
    
    logger.info(f"Training parameters: {params}")
    return params

def train_pose_model(data_yaml_path, model_name="yolo11n-pose", **kwargs):
    """
    Train YOLO pose estimation model
    
    Args:
        data_yaml_path (Path): Path to dataset configuration
        model_name (str): Model name or path
        **kwargs: Additional training parameters
    """
    logger = logging.getLogger(__name__)
    
    logger.info("=== Starting Pose Model Training ===")
    
    # Validate dataset
    dataset_config = validate_dataset_config(data_yaml_path)
    
    # Setup model
    model = setup_model(model_name, pretrained=True)
    
    # Configure training parameters
    train_params = configure_training_parameters()
    train_params.update(kwargs)  # Override with custom parameters
    
    # Training arguments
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
        'name': f"pose_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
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
        'box': 7.5,  # Box loss weight
        'cls': 0.5,  # Classification loss weight  
        'kobj': 1.0, # Keypoint objectness loss weight
        'pose': 12.0, # Pose loss weight
        'dfl': 1.5,  # DFL loss weight
        'hsv_h': 0.015,  # Hue augmentation
        'hsv_s': 0.7,    # Saturation augmentation
        'hsv_v': 0.4,    # Value augmentation
        'degrees': 0.0,   # Rotation augmentation (degrees)
        'translate': 0.1, # Translation augmentation
        'scale': 0.5,     # Scale augmentation
        'shear': 0.0,     # Shear augmentation
        'perspective': 0.0, # Perspective augmentation
        'flipud': 0.0,    # Vertical flip probability
        'fliplr': 0.5,    # Horizontal flip probability
        'mosaic': 1.0,    # Mosaic augmentation probability
        'mixup': 0.0,     # MixUp augmentation probability
        'copy_paste': 0.0 # Copy-paste augmentation probability
    }
    
    logger.info(f"Training arguments: {train_args}")
    
    # Start training
    logger.info("Starting training...")
    try:
        results = model.train(**train_args)
        
        # Save custom model
        best_model_path = CUSTOM_MODELS["player_pose"]
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Copy best model
        if hasattr(results, 'best'):
            import shutil
            shutil.copy2(results.best, best_model_path)
            logger.info(f"Best model saved to: {best_model_path}")
        
        logger.info("=== Training Completed Successfully ===")
        return results
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def validate_trained_model(model_path, data_yaml_path):
    """
    Validate trained model performance
    
    Args:
        model_path (Path): Path to trained model
        data_yaml_path (Path): Path to dataset configuration
    """
    logger = logging.getLogger(__name__)
    
    logger.info("=== Validating Trained Model ===")
    
    try:
        model = YOLO(str(model_path))
        
        # Run validation
        results = model.val(
            data=str(data_yaml_path),
            imgsz=TRAINING_CONFIG['image_size'],
            batch=TRAINING_CONFIG['batch_size'],
            device=TRAINING_CONFIG['device'],
            plots=True,
            save_json=True,
            project=str(OUTPUTS_DIR / "validation_runs"),
            name=f"pose_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        
        # Print metrics
        logger.info("Validation Results:")
        if hasattr(results, 'box'):
            logger.info(f"  Box mAP@0.5: {results.box.map50:.4f}")
            logger.info(f"  Box mAP@0.5:0.95: {results.box.map:.4f}")
        
        if hasattr(results, 'pose'):
            logger.info(f"  Pose mAP@0.5: {results.pose.map50:.4f}")
            logger.info(f"  Pose mAP@0.5:0.95: {results.pose.map:.4f}")
        
        logger.info("Model validation completed")
        return results
        
    except Exception as e:
        logger.error(f"Model validation failed: {str(e)}")
        raise

def main():
    """Main training function"""
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Configuration
        data_yaml_path = DATASET_CONFIG["data_yaml"]
        model_name = "yolo11n-pose"  # or "yolo11m-pose" for better accuracy
        
        # Custom training parameters (optional)
        custom_params = {
            # 'epochs': 50,
            # 'batch': 8,
            # 'imgsz': 416,
        }
        
        logger.info(f"Starting training with data: {data_yaml_path}")
        logger.info(f"Model: {model_name}")
        
        # Train model
        results = train_pose_model(
            data_yaml_path=data_yaml_path,
            model_name=model_name,
            **custom_params
        )
        
        # Validate trained model
        best_model = CUSTOM_MODELS["player_pose"]
        if best_model.exists():
            validate_trained_model(best_model, data_yaml_path)
        
        logger.info("=== Training Pipeline Completed ===")
        logger.info(f"Best model saved at: {best_model}")
        logger.info("Next steps:")
        logger.info("1. Review training plots in outputs/training_runs/")
        logger.info("2. Test model with inference scripts")
        logger.info("3. Export model for deployment if satisfied with results")
        
        return True
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)