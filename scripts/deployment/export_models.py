#!/usr/bin/env python3
"""
Export trained models for deployment
Converts models to various formats for different deployment scenarios
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import CUSTOM_MODELS, EXPORT_FORMATS, OUTPUTS_DIR

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics not installed. Install with: pip install ultralytics")
    sys.exit(1)

def setup_logging():
    """Setup logging"""
    log_dir = OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"model_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def export_yolo_model(model_path, formats, output_dir):
    """
    Export YOLO model to specified formats
    
    Args:
        model_path (Path): Path to trained YOLO model
        formats (list): List of export formats
        output_dir (Path): Output directory
        
    Returns:
        dict: Export results
    """
    logger = logging.getLogger(__name__)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return {}
    
    logger.info(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    export_results = {}
    
    for format_type in formats:
        try:
            logger.info(f"Exporting to {format_type}...")
            
            # Export model
            exported_path = model.export(
                format=format_type,
                imgsz=640,
                half=False,  # Use FP16 if needed
                int8=False,  # Use INT8 quantization if needed
                dynamic=False,  # Dynamic axes for ONNX
                simplify=True,  # Simplify ONNX model
                opset=11,  # ONNX opset version
                workspace=4,  # TensorRT workspace size (GB)
                nms=True,  # Add NMS to model
                lr=0.001,  # Learning rate for CoreML
                decay=0.0005  # Weight decay for CoreML
            )
            
            export_results[format_type] = str(exported_path)
            logger.info(f"Successfully exported to {format_type}: {exported_path}")
            
        except Exception as e:
            logger.error(f"Failed to export to {format_type}: {e}")
            export_results[format_type] = None
    
    return export_results

def create_deployment_package(export_results, model_name, output_dir):
    """
    Create deployment package with exported models and metadata
    
    Args:
        export_results (dict): Export results
        model_name (str): Model name
        output_dir (Path): Output directory
    """
    import json
    import shutil
    
    logger = logging.getLogger(__name__)
    
    # Create package directory
    package_dir = output_dir / f"{model_name}_deployment_package"
    package_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy exported models
    models_dir = package_dir / "models"
    models_dir.mkdir(exist_ok=True)
    
    for format_type, model_path in export_results.items():
        if model_path and Path(model_path).exists():
            dest_path = models_dir / f"{model_name}.{format_type}"
            shutil.copy2(model_path, dest_path)
            logger.info(f"Copied {format_type} model to package")
    
    # Create deployment metadata
    metadata = {
        "model_name": model_name,
        "export_timestamp": datetime.now().isoformat(),
        "available_formats": list(export_results.keys()),
        "deployment_info": {
            "onnx": {
                "description": "Cross-platform inference with ONNX Runtime",
                "use_case": "General deployment, edge devices",
                "requirements": ["onnxruntime", "opencv-python", "numpy"]
            },
            "engine": {
                "description": "Optimized for NVIDIA GPUs with TensorRT",
                "use_case": "High-performance GPU inference",
                "requirements": ["tensorrt", "pycuda", "opencv-python"]
            },
            "coreml": {
                "description": "Apple devices (iOS, macOS)",
                "use_case": "Apple ecosystem deployment",
                "requirements": ["coremltools", "opencv-python"]
            },
            "torchscript": {
                "description": "PyTorch deployment without Python dependency",
                "use_case": "C++ deployment, mobile apps",
                "requirements": ["libtorch", "opencv"]
            }
        },
        "model_specs": {
            "input_size": [640, 640],
            "num_classes": 1,  # Adjust based on model
            "confidence_threshold": 0.5,
            "iou_threshold": 0.45
        }
    }
    
    # Save metadata
    metadata_file = package_dir / "deployment_info.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Create inference example
    inference_example = package_dir / "inference_example.py"
    create_inference_example(inference_example, model_name)
    
    logger.info(f"Deployment package created: {package_dir}")

def create_inference_example(output_file, model_name):
    """Create example inference script"""
    
    example_code = f'''#!/usr/bin/env python3
"""
Example inference script for {model_name} model
Demonstrates how to use the exported model for inference
"""

import cv2
import numpy as np

# Example for ONNX inference
try:
    import onnxruntime as ort
    
    def load_onnx_model(model_path):
        """Load ONNX model"""
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(model_path, providers=providers)
        return session
    
    def preprocess_image(image, input_size=(640, 640)):
        """Preprocess image for inference"""
        # Resize image
        resized = cv2.resize(image, input_size)
        
        # Normalize and transpose
        input_tensor = resized.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))  # HWC to CHW
        input_tensor = np.expand_dims(input_tensor, axis=0)  # Add batch dimension
        
        return input_tensor
    
    def run_inference(session, input_tensor):
        """Run inference with ONNX model"""
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {{input_name: input_tensor}})
        return outputs[0]  # Return first output
    
    def postprocess_results(outputs, confidence_threshold=0.5):
        """Postprocess model outputs"""
        # This is a simplified example - adjust based on your model output format
        detections = []
        
        for detection in outputs[0]:  # Assuming batch size 1
            if detection[4] > confidence_threshold:  # Confidence
                detections.append({{
                    'bbox': detection[:4],
                    'confidence': detection[4],
                    'class': int(detection[5]) if len(detection) > 5 else 0
                }})
        
        return detections
    
    def main():
        """Main inference example"""
        # Load model
        model_path = "models/{model_name}.onnx"
        session = load_onnx_model(model_path)
        
        # Load and preprocess image
        image_path = "test_image.jpg"  # Replace with actual image
        image = cv2.imread(image_path)
        
        if image is None:
            print("Could not load image")
            return
        
        input_tensor = preprocess_image(image)
        
        # Run inference
        outputs = run_inference(session, input_tensor)
        
        # Postprocess results
        detections = postprocess_results(outputs)
        
        print(f"Found {{len(detections)}} detections")
        for i, det in enumerate(detections):
            print(f"Detection {{i+1}}: Confidence={{det['confidence']:.3f}}")
    
    if __name__ == "__main__":
        main()

except ImportError:
    print("ONNX Runtime not installed. Install with: pip install onnxruntime")
'''
    
    with open(output_file, 'w') as f:
        f.write(example_code)

def main():
    """Main export function"""
    
    # Setup logging
    logger = setup_logging()
    
    logger.info("=== Starting Model Export ===")
    
    try:
        export_dir = OUTPUTS_DIR / "exported_models"
        export_dir.mkdir(parents=True, exist_ok=True)
        
        # Models to export
        models_to_export = {
            "player_pose": CUSTOM_MODELS["player_pose"],
            "ball_detector": CUSTOM_MODELS["ball_detector"]
        }
        
        # Export formats
        formats = ["onnx", "torchscript"]  # Start with most compatible formats
        
        all_results = {}
        
        for model_name, model_path in models_to_export.items():
            if model_path.exists():
                logger.info(f"Exporting {model_name}...")
                
                export_results = export_yolo_model(model_path, formats, export_dir)
                all_results[model_name] = export_results
                
                # Create deployment package
                create_deployment_package(export_results, model_name, export_dir)
                
            else:
                logger.warning(f"Model not found, skipping: {model_path}")
        
        # Create summary
        summary_file = export_dir / "export_summary.json"
        with open(summary_file, 'w') as f:
            import json
            json.dump(all_results, f, indent=2)
        
        logger.info("=== Model Export Completed ===")
        logger.info(f"Exported models saved to: {export_dir}")
        logger.info("Available deployment packages:")
        
        for model_name in all_results.keys():
            package_dir = export_dir / f"{model_name}_deployment_package"
            if package_dir.exists():
                logger.info(f"  - {model_name}: {package_dir}")
        
        return True
        
    except Exception as e:
        logger.error(f"Model export failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)