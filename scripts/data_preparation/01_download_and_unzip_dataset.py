"""
Download and unzip padel pose dataset
Downloads sample padel pose dataset and extracts to the appropriate directory structure
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
import shutil
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import DATASET_CONFIG, ensure_directories

def download_file(url, destination, chunk_size=8192):
    """
    Download file from URL with progress bar
    
    Args:
        url (str): URL to download from
        destination (Path): Destination file path
        chunk_size (int): Download chunk size in bytes
    """
    print(f"Downloading from: {url}")
    print(f"Destination: {destination}")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(destination, 'wb') as file:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        file.write(chunk)
                        pbar.update(len(chunk))
                        
        print(f"Download completed: {destination}")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"Download failed: {e}")
        return False

def extract_dataset(zip_path, extract_to):
    """
    Extract zip file to specified directory
    
    Args:
        zip_path (Path): Path to zip file
        extract_to (Path): Directory to extract to
    """
    print(f"Extracting {zip_path} to {extract_to}")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get list of files to show progress
            file_list = zip_ref.namelist()
            
            with tqdm(total=len(file_list), desc="Extracting") as pbar:
                for file in file_list:
                    zip_ref.extract(file, extract_to)
                    pbar.update(1)
                    
        print(f"Extraction completed to: {extract_to}")
        return True
        
    except zipfile.BadZipFile:
        print(f"Error: {zip_path} is not a valid zip file")
        return False
    except Exception as e:
        print(f"Extraction failed: {e}")
        return False

def organize_dataset_structure(extracted_path, target_path):
    """
    Organize extracted dataset into YOLO format structure
    
    Args:
        extracted_path (Path): Path where dataset was extracted
        target_path (Path): Target path for organized dataset
    """
    print(f"Organizing dataset structure...")
    print(f"From: {extracted_path}")
    print(f"To: {target_path}")
    
    try:
        # Look for common dataset folder structures
        possible_dirs = [
            extracted_path / "padel_pose_dataset",
            extracted_path / "dataset", 
            extracted_path / "data",
            extracted_path
        ]
        
        source_dir = None
        for dir_path in possible_dirs:
            if dir_path.exists():
                # Check if it contains train/val folders or images
                if any((dir_path / folder).exists() for folder in ["train", "val", "images", "labels"]):
                    source_dir = dir_path
                    break
        
        if source_dir is None:
            print("Warning: Could not find standard dataset structure")
            source_dir = extracted_path
        
        # Create target directory structure
        target_path.mkdir(parents=True, exist_ok=True)
        
        # Copy organized structure
        if source_dir != target_path:
            if target_path.exists():
                shutil.rmtree(target_path)
            shutil.copytree(source_dir, target_path)
        
        print("Dataset organization completed")
        return True
        
    except Exception as e:
        print(f"Dataset organization failed: {e}")
        return False

def verify_dataset_structure(dataset_path):
    """
    Verify that the dataset has the expected structure
    
    Args:
        dataset_path (Path): Path to dataset directory
    """
    print(f"Verifying dataset structure at: {dataset_path}")
    
    expected_dirs = [
        "train/images", "train/labels",
        "val/images", "val/labels"
    ]
    
    missing_dirs = []
    for dir_name in expected_dirs:
        dir_path = dataset_path / dir_name
        if not dir_path.exists():
            missing_dirs.append(dir_name)
        else:
            # Count files in directory
            files = list(dir_path.glob("*"))
            print(f"  {dir_name}: {len(files)} files")
    
    if missing_dirs:
        print(f"Warning: Missing directories: {missing_dirs}")
        print("You may need to create test set or manually organize the dataset")
    else:
        print("Dataset structure verification passed!")
    
    return len(missing_dirs) == 0

def main():
    """Main function to download and prepare dataset"""
    print("=== Padel Pose Dataset Download and Setup ===")
    
    # Ensure directories exist
    ensure_directories()
    
    # Configuration
    dataset_url = "https://example.com/padel_pose_dataset.zip"  # Replace with actual URL
    download_dir = DATASET_CONFIG["raw_videos_dir"] 
    dataset_zip = download_dir / "padel_pose_dataset.zip"
    extract_dir = download_dir / "extracted"
    target_dataset_dir = DATASET_CONFIG["pose_dataset_dir"]
    
    print(f"Dataset will be saved to: {target_dataset_dir}")
    
    # Step 1: Create directories
    download_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 2: Download dataset (if URL is provided)
    if dataset_url.startswith("http"):
        if not dataset_zip.exists():
            print("Starting dataset download...")
            if not download_file(dataset_url, dataset_zip):
                print("Failed to download dataset. Please check URL or download manually.")
                return False
        else:
            print(f"Dataset already downloaded: {dataset_zip}")
    else:
        print(f"Please place your dataset zip file at: {dataset_zip}")
        if not dataset_zip.exists():
            print("Dataset zip file not found. Exiting.")
            return False
    
    # Step 3: Extract dataset
    if not extract_dataset(dataset_zip, extract_dir):
        return False
    
    # Step 4: Organize dataset structure
    if not organize_dataset_structure(extract_dir, target_dataset_dir):
        return False
    
    # Step 5: Verify structure
    verify_dataset_structure(target_dataset_dir)
    
    # Step 6: Cleanup
    print("Cleaning up temporary files...")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    
    # Optional: Remove zip file to save space
    # dataset_zip.unlink() if dataset_zip.exists() else None
    
    print("=== Dataset preparation completed! ===")
    print(f"Dataset location: {target_dataset_dir}")
    print("Next steps:")
    print("1. Run 02_create_yolo_dataset_config.py to update data.yaml")
    print("2. Run 03_split_dataset.py if you need to create train/val/test splits")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)