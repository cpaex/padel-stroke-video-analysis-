"""
Train court keypoint detection model using PyTorch
Uses ResNet50 backbone to detect 14 court keypoints for padel court analysis
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from pathlib import Path
import json
import logging
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
import os

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import (
    DATASET_CONFIG, TRAINING_CONFIG, CUSTOM_MODELS,
    OUTPUTS_DIR, LOGGING_CONFIG, COURT_KEYPOINTS
)

def setup_logging():
    """Setup logging configuration"""
    log_dir = OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"court_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG["level"]),
        format=LOGGING_CONFIG["format"],
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class CourtKeypointsDataset(Dataset):
    """
    Dataset class for court keypoint detection
    Loads images and corresponding keypoint annotations
    """
    
    def __init__(self, images_dir, annotations_file, transform=None, image_size=(224, 224)):
        """
        Initialize dataset
        
        Args:
            images_dir (str): Directory containing images
            annotations_file (str): JSON file with keypoint annotations
            transform: Image transforms to apply
            image_size (tuple): Target image size
        """
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.image_size = image_size
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
        
        self.image_files = list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        
        # Filter annotations to only include images that exist
        self.valid_annotations = []
        for image_file in self.image_files:
            image_name = image_file.name
            if image_name in self.annotations:
                self.valid_annotations.append({
                    'image_path': image_file,
                    'keypoints': self.annotations[image_name]['keypoints']
                })
        
        print(f"Dataset loaded: {len(self.valid_annotations)} images with annotations")
    
    def __len__(self):
        return len(self.valid_annotations)
    
    def __getitem__(self, idx):
        """
        Get item from dataset
        
        Args:
            idx (int): Item index
            
        Returns:
            tuple: (image_tensor, keypoints_tensor)
        """
        annotation = self.valid_annotations[idx]
        image_path = annotation['image_path']
        keypoints = annotation['keypoints']
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Normalize keypoints to target image size
        keypoints_array = np.array(keypoints)  # Shape: (14, 2) for 14 keypoints
        
        # Scale keypoints from original image size to target size
        scale_x = self.image_size[0] / original_size[0]
        scale_y = self.image_size[1] / original_size[1]
        
        keypoints_array[:, 0] *= scale_x  # x coordinates
        keypoints_array[:, 1] *= scale_y  # y coordinates
        
        # Normalize keypoints to [0, 1] range
        keypoints_array[:, 0] /= self.image_size[0]
        keypoints_array[:, 1] /= self.image_size[1]
        
        # Flatten keypoints for network output (14 * 2 = 28 values)
        keypoints_tensor = torch.FloatTensor(keypoints_array.flatten())
        
        return image, keypoints_tensor

def create_sample_annotations(images_dir, output_file):
    """
    Create sample annotations file for development/testing
    In practice, you would use actual court keypoint annotations
    
    Args:
        images_dir (Path): Directory containing images
        output_file (Path): Output JSON file path
    """
    logger = logging.getLogger(__name__)
    
    images = list(Path(images_dir).glob("*.jpg")) + list(Path(images_dir).glob("*.png"))
    
    if not images:
        logger.warning(f"No images found in {images_dir}")
        return
    
    # Sample keypoints for a standard padel court (normalized to image dimensions)
    # These are placeholder values - replace with actual annotations
    sample_keypoints = [
        [0.1, 0.1],   # left_baseline_left
        [0.1, 0.9],   # left_baseline_right
        [0.3, 0.2],   # left_service_line_left
        [0.3, 0.8],   # left_service_line_right
        [0.5, 0.3],   # center_service_line_top
        [0.5, 0.7],   # center_service_line_bottom
        [0.7, 0.2],   # right_service_line_left
        [0.7, 0.8],   # right_service_line_right
        [0.9, 0.1],   # right_baseline_left
        [0.9, 0.9],   # right_baseline_right
        [0.5, 0.45],  # net_left
        [0.5, 0.55],  # net_right
        [0.05, 0.5],  # left_sideline_top
        [0.05, 0.5],  # left_sideline_bottom
        [0.95, 0.5],  # right_sideline_top
        [0.95, 0.5],  # right_sideline_bottom
    ]
    
    annotations = {}
    for image_path in images:
        # In practice, load actual keypoint coordinates from your annotation tool
        # For now, use sample keypoints with some random variation
        keypoints = []
        for kp in sample_keypoints:
            # Add small random variation
            noise_x = np.random.normal(0, 0.02)
            noise_y = np.random.normal(0, 0.02)
            keypoints.append([
                max(0, min(1, kp[0] + noise_x)),
                max(0, min(1, kp[1] + noise_y))
            ])
        
        annotations[image_path.name] = {
            'keypoints': keypoints,
            'image_size': [640, 480]  # Sample size
        }
    
    # Save annotations
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    logger.info(f"Sample annotations created: {output_file}")
    logger.warning("These are sample annotations! Replace with actual court keypoint data.")

class CourtKeypointModel(nn.Module):
    """
    Court keypoint detection model using ResNet50 backbone
    """
    
    def __init__(self, num_keypoints=14):
        """
        Initialize model
        
        Args:
            num_keypoints (int): Number of keypoints to detect
        """
        super(CourtKeypointModel, self).__init__()
        
        self.num_keypoints = num_keypoints
        
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(pretrained=True)
        
        # Replace final layer for keypoint regression
        # ResNet50 has 2048 features before the final layer
        self.backbone.fc = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_keypoints * 2)  # x, y for each keypoint
        )
        
        # Initialize final layer
        nn.init.normal_(self.backbone.fc[-1].weight, std=0.001)
        nn.init.constant_(self.backbone.fc[-1].bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input images
            
        Returns:
            torch.Tensor: Keypoint predictions (batch_size, num_keypoints * 2)
        """
        return self.backbone(x)

def create_data_transforms(image_size=(224, 224)):
    """
    Create data transforms for training and validation
    
    Args:
        image_size (tuple): Target image size
        
    Returns:
        tuple: (train_transform, val_transform)
    """
    
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_court_model(train_loader, val_loader, num_epochs=100, learning_rate=0.001, device='cuda'):
    """
    Train court keypoint detection model
    
    Args:
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        num_epochs (int): Number of training epochs
        learning_rate (float): Learning rate
        device (str): Device to train on
    """
    logger = logging.getLogger(__name__)
    
    # Initialize model
    model = CourtKeypointModel(num_keypoints=len(COURT_KEYPOINTS))
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    
    # Training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    logger.info(f"Starting training on {device}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, keypoints) in enumerate(train_loader):
            images = images.to(device)
            keypoints = keypoints.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, keypoints)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                logger.info(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, keypoints in val_loader:
                images = images.to(device)
                keypoints = keypoints.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, keypoints)
                val_loss += loss.item()
        
        # Calculate average losses
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        logger.info(f'Epoch {epoch+1}/{num_epochs}:')
        logger.info(f'  Train Loss: {avg_train_loss:.6f}')
        logger.info(f'  Val Loss: {avg_val_loss:.6f}')
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss if avg_val_loss > 0 else avg_train_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss or (avg_val_loss == 0 and avg_train_loss < best_val_loss):
            best_val_loss = min(avg_val_loss, avg_train_loss) if avg_val_loss == 0 else avg_val_loss
            
            # Save model
            model_path = CUSTOM_MODELS["court_keypoints"]
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
            }, model_path)
            
            logger.info(f'Best model saved: {model_path}')
        
        # Early stopping
        if epoch > 30 and len(train_losses) > 10:
            recent_losses = train_losses[-10:]
            if max(recent_losses) - min(recent_losses) < 1e-6:
                logger.info("Early stopping: loss plateaued")
                break
    
    # Plot training history
    plot_training_history(train_losses, val_losses)
    
    logger.info("Training completed!")
    return model, train_losses, val_losses

def plot_training_history(train_losses, val_losses):
    """
    Plot training history
    
    Args:
        train_losses (list): Training losses
        val_losses (list): Validation losses
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    if val_losses and max(val_losses) > 0:
        plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Court Keypoint Model Training History')
    plt.legend()
    plt.grid(True)
    
    # Save plot
    plot_path = OUTPUTS_DIR / "visualizations" / "training_plots" / f"court_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Training plot saved: {plot_path}")

def test_model_prediction(model_path, test_image_path, device='cuda'):
    """
    Test trained model on a sample image
    
    Args:
        model_path (Path): Path to trained model
        test_image_path (Path): Path to test image
        device (str): Device to run on
    """
    logger = logging.getLogger(__name__)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return
    
    if not test_image_path.exists():
        logger.error(f"Test image not found: {test_image_path}")
        return
    
    # Load model
    model = CourtKeypointModel(num_keypoints=len(COURT_KEYPOINTS))
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Load and preprocess image
    image = Image.open(test_image_path).convert('RGB')
    original_size = image.size
    
    _, val_transform = create_data_transforms()
    image_tensor = val_transform(image).unsqueeze(0).to(device)
    
    # Predict keypoints
    with torch.no_grad():
        predictions = model(image_tensor)
        keypoints = predictions.cpu().numpy()[0]  # Remove batch dimension
        
        # Reshape to (num_keypoints, 2)
        keypoints = keypoints.reshape(-1, 2)
        
        # Denormalize keypoints to original image coordinates
        keypoints[:, 0] *= original_size[0]  # x coordinates
        keypoints[:, 1] *= original_size[1]  # y coordinates
    
    # Visualize results
    image_np = cv2.imread(str(test_image_path))
    for i, (x, y) in enumerate(keypoints):
        cv2.circle(image_np, (int(x), int(y)), 5, (0, 255, 0), -1)
        cv2.putText(image_np, str(i), (int(x)+5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # Save result
    output_path = OUTPUTS_DIR / "test_runs" / f"court_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image_np)
    
    logger.info(f"Test result saved: {output_path}")
    logger.info(f"Predicted keypoints: {keypoints.tolist()}")

def main():
    """Main training function"""
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Configuration
        dataset_dir = DATASET_CONFIG["pose_dataset_dir"]
        train_images_dir = dataset_dir / "train" / "images"
        val_images_dir = dataset_dir / "val" / "images"
        
        # Annotations file (you need to create this with actual court keypoint data)
        annotations_file = dataset_dir / "court_annotations.json"
        
        # Create sample annotations if not exists
        if not annotations_file.exists():
            logger.warning("Court annotations not found. Creating sample annotations.")
            logger.warning("Replace these with actual court keypoint annotations!")
            create_sample_annotations(train_images_dir, annotations_file)
        
        # Device configuration
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        
        # Data transforms
        train_transform, val_transform = create_data_transforms(image_size=(224, 224))
        
        # Create datasets
        train_dataset = CourtKeypointsDataset(
            train_images_dir, annotations_file, transform=train_transform
        )
        
        val_dataset = CourtKeypointsDataset(
            val_images_dir, annotations_file, transform=val_transform
        ) if val_images_dir.exists() else None
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True
        ) if val_dataset else None
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset) if val_dataset else 0}")
        
        # Train model
        model, train_losses, val_losses = train_court_model(
            train_loader, val_loader,
            num_epochs=100,
            learning_rate=0.001,
            device=device
        )
        
        # Test model
        best_model_path = CUSTOM_MODELS["court_keypoints"]
        if best_model_path.exists() and len(list(train_images_dir.glob("*.jpg"))) > 0:
            test_image = list(train_images_dir.glob("*.jpg"))[0]
            test_model_prediction(best_model_path, test_image, device)
        
        logger.info("=== Court Keypoint Training Completed ===")
        logger.info(f"Best model saved at: {best_model_path}")
        logger.info("Next steps:")
        logger.info("1. Collect and annotate more court images with actual keypoints")
        logger.info("2. Test model on validation set")
        logger.info("3. Integrate with video analysis pipeline")
        
        return True
        
    except Exception as e:
        logger.error(f"Court keypoint training failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)