"""
Create and update YOLO dataset configuration file (data.yaml)
Automatically generates data.yaml based on actual dataset structure
"""

import os
import sys
import yaml
from pathlib import Path
from collections import Counter

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import DATASET_CONFIG, PROJECT_ROOT

def scan_dataset_structure(dataset_path):
    """
    Scan dataset directory and return structure information
    
    Args:
        dataset_path (Path): Path to dataset root
        
    Returns:
        dict: Dataset structure information
    """
    structure = {
        "splits": {},
        "classes": set(),
        "total_images": 0,
        "total_labels": 0
    }
    
    print(f"Scanning dataset at: {dataset_path}")
    
    # Common split names
    split_names = ["train", "val", "test", "valid"]
    
    for split in split_names:
        split_path = dataset_path / split
        if split_path.exists():
            images_path = split_path / "images"
            labels_path = split_path / "labels"
            
            # Count images
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            images = []
            if images_path.exists():
                for ext in image_extensions:
                    images.extend(images_path.glob(f"*{ext}"))
                    images.extend(images_path.glob(f"*{ext.upper()}"))
            
            # Count labels
            labels = []
            if labels_path.exists():
                labels.extend(labels_path.glob("*.txt"))
            
            if images or labels:
                structure["splits"][split] = {
                    "images_count": len(images),
                    "labels_count": len(labels),
                    "images_path": f"{split}/images",
                    "labels_path": f"{split}/labels"
                }
                
                structure["total_images"] += len(images)
                structure["total_labels"] += len(labels)
                
                print(f"  {split}: {len(images)} images, {len(labels)} labels")
                
                # Extract classes from labels
                structure["classes"].update(extract_classes_from_labels(labels))
    
    return structure

def extract_classes_from_labels(label_files):
    """
    Extract class indices from YOLO label files
    
    Args:
        label_files (list): List of label file paths
        
    Returns:
        set: Set of class indices found in labels
    """
    classes = set()
    
    for label_file in label_files[:100]:  # Sample first 100 files
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if parts:
                            class_id = int(parts[0])
                            classes.add(class_id)
        except (ValueError, IOError) as e:
            print(f"Warning: Could not read {label_file}: {e}")
    
    return classes

def create_data_yaml(dataset_path, structure, output_path):
    """
    Create data.yaml configuration file
    
    Args:
        dataset_path (Path): Path to dataset root
        structure (dict): Dataset structure information  
        output_path (Path): Output path for data.yaml
    """
    
    # Base configuration
    config = {
        "path": str(dataset_path.absolute()),
        "train": structure["splits"].get("train", {}).get("images_path", "train/images"),
        "val": structure["splits"].get("val", {}).get("images_path", "val/images"),
    }
    
    # Add test split if it exists
    if "test" in structure["splits"]:
        config["test"] = structure["splits"]["test"]["images_path"]
    
    # Number of classes
    num_classes = len(structure["classes"]) if structure["classes"] else 1
    config["nc"] = num_classes
    
    # Class names (default to person for pose estimation)
    if structure["classes"]:
        class_names = {i: f"class_{i}" for i in sorted(structure["classes"])}
        # For pose estimation, typically class 0 is person
        if 0 in class_names:
            class_names[0] = "person"
    else:
        class_names = {0: "person"}
    
    config["names"] = class_names
    
    # Pose estimation specific configuration
    config.update({
        "kpt_shape": [20, 3],  # 20 keypoints, 3 dimensions (x, y, visibility)
        "skeleton": [
            [0, 1], [0, 2], [1, 3], [2, 4],  # Head connections
            [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  # Upper body
            [5, 11], [6, 12], [11, 12],  # Torso
            [11, 13], [13, 15], [12, 14], [14, 16],  # Lower body  
            [9, 17], [10, 18], [15, 19], [16, 19]  # Custom padel keypoints
        ],
        "keypoint_names": [
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle",
            "padel_racket_grip", "padel_racket_head", "foot_center"
        ]
    })
    
    print(f"Creating data.yaml at: {output_path}")
    
    # Write YAML file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print("data.yaml created successfully!")
    return config

def validate_dataset_config(config, dataset_path):
    """
    Validate the generated dataset configuration
    
    Args:
        config (dict): Dataset configuration
        dataset_path (Path): Dataset root path
    """
    print("\n=== Validating Dataset Configuration ===")
    
    issues = []
    
    # Check if paths exist
    for split in ["train", "val", "test"]:
        if split in config:
            split_path = dataset_path / config[split]
            if not split_path.exists():
                issues.append(f"Missing {split} directory: {split_path}")
    
    # Check class consistency
    if config["nc"] != len(config["names"]):
        issues.append(f"Class count mismatch: nc={config['nc']}, names={len(config['names'])}")
    
    # Check keypoint configuration
    if "kpt_shape" in config:
        expected_kpts = config["kpt_shape"][0]
        if "keypoint_names" in config and len(config["keypoint_names"]) != expected_kpts:
            issues.append(f"Keypoint count mismatch: kpt_shape={expected_kpts}, names={len(config['keypoint_names'])}")
    
    if issues:
        print("⚠️  Validation Issues Found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ Dataset configuration validation passed!")
    
    return len(issues) == 0

def print_dataset_summary(structure):
    """Print summary of dataset structure"""
    print("\n=== Dataset Summary ===")
    print(f"Total images: {structure['total_images']}")
    print(f"Total labels: {structure['total_labels']}")
    print(f"Classes found: {sorted(structure['classes']) if structure['classes'] else 'None'}")
    print(f"Data splits: {list(structure['splits'].keys())}")
    
    for split, info in structure['splits'].items():
        print(f"  {split}: {info['images_count']} images, {info['labels_count']} labels")

def main():
    """Main function to create dataset configuration"""
    print("=== Creating YOLO Dataset Configuration ===")
    
    # Paths
    dataset_path = DATASET_CONFIG["pose_dataset_dir"]
    output_yaml = DATASET_CONFIG["data_yaml"]
    
    if not dataset_path.exists():
        print(f"Error: Dataset directory not found: {dataset_path}")
        print("Please run 01_download_and_unzip_dataset.py first")
        return False
    
    # Scan dataset structure
    structure = scan_dataset_structure(dataset_path)
    
    if not structure["splits"]:
        print("Error: No valid dataset splits found")
        print("Expected structure: dataset_root/train|val|test/images|labels/")
        return False
    
    # Print summary
    print_dataset_summary(structure)
    
    # Create data.yaml
    config = create_data_yaml(dataset_path, structure, output_yaml)
    
    # Validate configuration
    validate_dataset_config(config, dataset_path)
    
    print(f"\n=== Configuration Complete ===")
    print(f"Data config saved to: {output_yaml}")
    print("Next steps:")
    print("1. Review the generated data.yaml file")
    print("2. Update class names if needed")
    print("3. Run training scripts")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)