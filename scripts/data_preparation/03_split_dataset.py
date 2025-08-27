"""
Split dataset into train, validation, and test sets
Creates proper YOLO dataset structure with corresponding image-label pairs
"""

import os
import sys
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import DATASET_CONFIG

def find_image_label_pairs(source_dir):
    """
    Find matching image-label pairs in source directory
    
    Args:
        source_dir (Path): Source directory containing images and labels
        
    Returns:
        list: List of (image_path, label_path) tuples
    """
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
    
    # Find all images
    images = []
    for ext in image_extensions:
        images.extend(source_dir.glob(f"**/*{ext}"))
        images.extend(source_dir.glob(f"**/*{ext.upper()}"))
    
    pairs = []
    for image_path in images:
        # Look for corresponding label file
        label_path = image_path.parent / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            # Try same directory
            label_path = image_path.with_suffix('.txt')
        
        if label_path.exists():
            pairs.append((image_path, label_path))
        else:
            print(f"Warning: No label found for {image_path}")
    
    return pairs

def copy_pairs_to_split(pairs, target_dir, split_name):
    """
    Copy image-label pairs to target split directory
    
    Args:
        pairs (list): List of (image_path, label_path) tuples
        target_dir (Path): Target directory for dataset
        split_name (str): Split name (train, val, test)
    """
    images_dir = target_dir / split_name / "images"
    labels_dir = target_dir / split_name / "labels"
    
    # Create directories
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Copying {len(pairs)} pairs to {split_name} split...")
    
    for i, (image_path, label_path) in enumerate(pairs):
        # Copy image
        target_image = images_dir / image_path.name
        shutil.copy2(image_path, target_image)
        
        # Copy label
        target_label = labels_dir / label_path.name
        shutil.copy2(label_path, target_label)
        
        if (i + 1) % 100 == 0:
            print(f"  Copied {i + 1}/{len(pairs)} pairs")
    
    print(f"  Completed {split_name}: {len(pairs)} pairs")

def split_dataset(source_dir, target_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    Split dataset into train, validation, and test sets
    
    Args:
        source_dir (Path): Source directory containing images and labels
        target_dir (Path): Target directory for organized dataset
        train_ratio (float): Ratio for training set
        val_ratio (float): Ratio for validation set  
        test_ratio (float): Ratio for test set
        random_seed (int): Random seed for reproducible splits
    """
    
    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    
    print(f"=== Splitting Dataset ===")
    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    print(f"Ratios - Train: {train_ratio}, Val: {val_ratio}, Test: {test_ratio}")
    
    # Set random seed
    random.seed(random_seed)
    
    # Find image-label pairs
    pairs = find_image_label_pairs(source_dir)
    
    if not pairs:
        print("Error: No image-label pairs found in source directory")
        return False
    
    print(f"Found {len(pairs)} image-label pairs")
    
    # Shuffle pairs
    random.shuffle(pairs)
    
    # Calculate split sizes
    total_pairs = len(pairs)
    train_size = int(total_pairs * train_ratio)
    val_size = int(total_pairs * val_ratio)
    test_size = total_pairs - train_size - val_size  # Remaining goes to test
    
    print(f"Split sizes - Train: {train_size}, Val: {val_size}, Test: {test_size}")
    
    # Split the data
    train_pairs = pairs[:train_size]
    val_pairs = pairs[train_size:train_size + val_size]
    test_pairs = pairs[train_size + val_size:]
    
    # Create target directory
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy splits
    if train_pairs:
        copy_pairs_to_split(train_pairs, target_dir, "train")
    
    if val_pairs:
        copy_pairs_to_split(val_pairs, target_dir, "val")
    
    if test_pairs and test_size > 0:
        copy_pairs_to_split(test_pairs, target_dir, "test")
    
    return True

def stratified_split_by_classes(source_dir, target_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    Split dataset with stratification to maintain class distribution
    
    Args:
        source_dir (Path): Source directory containing images and labels
        target_dir (Path): Target directory for organized dataset  
        train_ratio (float): Ratio for training set
        val_ratio (float): Ratio for validation set
        test_ratio (float): Ratio for test set
        random_seed (int): Random seed for reproducible splits
    """
    
    print("=== Stratified Dataset Split ===")
    
    # Find pairs and extract class information
    pairs = find_image_label_pairs(source_dir)
    
    if not pairs:
        print("Error: No image-label pairs found")
        return False
    
    # Extract classes from each label file
    pair_classes = []
    for image_path, label_path in pairs:
        classes = set()
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        class_id = int(line.split()[0])
                        classes.add(class_id)
        except (ValueError, IOError):
            classes = {0}  # Default class
        
        # Use first class found or 0 for stratification
        pair_classes.append(list(classes)[0] if classes else 0)
    
    print(f"Found classes: {set(pair_classes)}")
    
    # Stratified split
    random.seed(random_seed)
    
    try:
        # First split: train vs (val + test)
        train_pairs, temp_pairs, _, temp_classes = train_test_split(
            pairs, pair_classes, 
            test_size=(val_ratio + test_ratio),
            stratify=pair_classes,
            random_state=random_seed
        )
        
        # Second split: val vs test
        if test_ratio > 0:
            val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
            val_pairs, test_pairs, _, _ = train_test_split(
                temp_pairs, temp_classes,
                test_size=(1 - val_ratio_adjusted),
                stratify=temp_classes,
                random_state=random_seed
            )
        else:
            val_pairs = temp_pairs
            test_pairs = []
        
    except ValueError as e:
        print(f"Stratification failed: {e}")
        print("Falling back to random split...")
        return split_dataset(source_dir, target_dir, train_ratio, val_ratio, test_ratio, random_seed)
    
    print(f"Stratified split sizes - Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")
    
    # Create target directory and copy splits
    target_dir.mkdir(parents=True, exist_ok=True)
    
    copy_pairs_to_split(train_pairs, target_dir, "train")
    if val_pairs:
        copy_pairs_to_split(val_pairs, target_dir, "val")
    if test_pairs:
        copy_pairs_to_split(test_pairs, target_dir, "test")
    
    return True

def validate_split(target_dir):
    """
    Validate the created dataset split
    
    Args:
        target_dir (Path): Target directory containing split dataset
    """
    print("\n=== Validating Dataset Split ===")
    
    splits = ["train", "val", "test"]
    total_images = 0
    total_labels = 0
    
    for split in splits:
        split_dir = target_dir / split
        if split_dir.exists():
            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            
            images_count = len(list(images_dir.glob("*"))) if images_dir.exists() else 0
            labels_count = len(list(labels_dir.glob("*.txt"))) if labels_dir.exists() else 0
            
            print(f"{split.capitalize()}: {images_count} images, {labels_count} labels")
            
            if images_count != labels_count:
                print(f"  ⚠️  Warning: Image/label count mismatch in {split}")
            
            total_images += images_count
            total_labels += labels_count
    
    print(f"\nTotal: {total_images} images, {total_labels} labels")
    
    if total_images == total_labels and total_images > 0:
        print("✅ Dataset split validation passed!")
        return True
    else:
        print("❌ Dataset split validation failed!")
        return False

def main():
    """Main function to split dataset"""
    
    print("=== Dataset Splitting Script ===")
    
    # Configuration
    source_dir = DATASET_CONFIG["pose_dataset_dir"] / "source"  # Adjust based on your structure
    target_dir = DATASET_CONFIG["pose_dataset_dir"]
    
    # Split ratios (must sum to 1.0)
    train_ratio = 0.8
    val_ratio = 0.15
    test_ratio = 0.05
    
    # Check if source directory exists
    possible_sources = [
        source_dir,
        DATASET_CONFIG["pose_dataset_dir"] / "all",
        DATASET_CONFIG["pose_dataset_dir"] / "images",
        DATASET_CONFIG["pose_dataset_dir"]
    ]
    
    source_found = None
    for src in possible_sources:
        if src.exists():
            # Check if it has images
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            has_images = any(src.glob(f"**/*{ext}") for ext in image_extensions)
            if has_images:
                source_found = src
                break
    
    if source_found is None:
        print("Error: No source directory with images found")
        print("Please organize your dataset as:")
        print("  - Place all images and labels in a 'source' or 'all' directory")
        print("  - Or run this after downloading/extracting your dataset")
        return False
    
    source_dir = source_found
    print(f"Using source directory: {source_dir}")
    
    # Check if split already exists
    if (target_dir / "train").exists():
        response = input("Split directories already exist. Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Split cancelled.")
            return True
        
        # Remove existing splits
        for split in ["train", "val", "test"]:
            split_dir = target_dir / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
    
    # Perform split
    print(f"\nSplit ratios: Train={train_ratio}, Val={val_ratio}, Test={test_ratio}")
    
    # Use stratified split for better class distribution
    use_stratified = input("Use stratified split to maintain class distribution? (y/n): ")
    
    if use_stratified.lower() == 'y':
        success = stratified_split_by_classes(
            source_dir, target_dir, train_ratio, val_ratio, test_ratio
        )
    else:
        success = split_dataset(
            source_dir, target_dir, train_ratio, val_ratio, test_ratio
        )
    
    if success:
        # Validate the split
        validate_split(target_dir)
        
        print("\n=== Split Complete ===")
        print("Next steps:")
        print("1. Run 02_create_yolo_dataset_config.py to update data.yaml")
        print("2. Start training with the training scripts")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)