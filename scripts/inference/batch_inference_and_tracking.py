"""
Batch inference and tracking for padel video analysis
Processes video files to detect players, track movement, detect ball, and identify court keypoints
"""

import sys
import cv2
import numpy as np
import pandas as pd
import pickle
import torch
from pathlib import Path
import logging
from datetime import datetime
import json

# Add project root to path  
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import (
    CUSTOM_MODELS, OUTPUTS_DIR, INFERENCE_CONFIG, TRACKING_CONFIG,
    BALL_CONFIG, PLAYER_CONFIG, VIDEO_CONFIG
)

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics not installed. Install with: pip install ultralytics")
    sys.exit(1)

def setup_logging():
    """Setup logging configuration"""
    log_dir = OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class VideoProcessor:
    """
    Main video processing class for padel analysis
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Load models
        self.pose_model = None
        self.ball_model = None
        self.court_model = None
        
        # Data storage
        self.player_detections = []
        self.ball_detections = []
        self.court_keypoints = None
        
        # Processing parameters
        self.frame_count = 0
        self.fps = VIDEO_CONFIG["fps"]
        
        self.load_models()
    
    def load_models(self):
        """Load trained models"""
        self.logger.info("Loading trained models...")
        
        # Load pose model
        pose_model_path = CUSTOM_MODELS["player_pose"]
        if pose_model_path.exists():
            self.pose_model = YOLO(str(pose_model_path))
            self.logger.info(f"Pose model loaded: {pose_model_path}")
        else:
            self.logger.warning(f"Pose model not found: {pose_model_path}")
            # Fallback to pre-trained model
            self.pose_model = YOLO("yolo11n-pose.pt")
            self.logger.info("Using pre-trained pose model")
        
        # Load ball detection model
        ball_model_path = CUSTOM_MODELS["ball_detector"]
        if ball_model_path.exists():
            self.ball_model = YOLO(str(ball_model_path))
            self.logger.info(f"Ball model loaded: {ball_model_path}")
        else:
            self.logger.warning(f"Ball model not found: {ball_model_path}")
            # Fallback to pre-trained model
            self.ball_model = YOLO("yolov8n.pt")
            self.logger.info("Using pre-trained detection model for ball")
        
        # Load court keypoint model
        court_model_path = CUSTOM_MODELS["court_keypoints"]
        if court_model_path.exists():
            self.logger.info(f"Court model found: {court_model_path}")
            self.load_court_model(court_model_path)
        else:
            self.logger.warning(f"Court model not found: {court_model_path}")
    
    def load_court_model(self, model_path):
        """
        Load court keypoint detection model
        
        Args:
            model_path (Path): Path to court model
        """
        try:
            # This would load the PyTorch court model
            # Implementation depends on your court model architecture
            checkpoint = torch.load(model_path, map_location='cpu')
            self.logger.info("Court keypoint model loaded successfully")
            # Store model for later use
            self.court_model = checkpoint
        except Exception as e:
            self.logger.error(f"Failed to load court model: {e}")
            self.court_model = None
    
    def detect_players_and_poses(self, frame, frame_idx):
        """
        Detect players and their poses using tracking
        
        Args:
            frame (np.ndarray): Input frame
            frame_idx (int): Frame index
            
        Returns:
            list: Player detections with tracking info
        """
        if self.pose_model is None:
            return []
        
        # Run tracking inference
        results = self.pose_model.track(
            source=frame,
            persist=True,
            tracker=TRACKING_CONFIG["tracker"],
            conf=INFERENCE_CONFIG["conf_threshold"],
            iou=INFERENCE_CONFIG["iou_threshold"],
            imgsz=640,
            classes=[0],  # Person class only
            verbose=False
        )
        
        detections = []
        
        if results and len(results) > 0:
            result = results[0]
            
            if result.boxes is not None:
                boxes = result.boxes.data.cpu().numpy()  # x1, y1, x2, y2, conf, class
                
                # Get tracking IDs if available
                track_ids = result.boxes.id.cpu().numpy() if result.boxes.id is not None else None
                
                # Get keypoints if available
                keypoints = result.keypoints.data.cpu().numpy() if result.keypoints is not None else None
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2, conf, cls = box
                    
                    detection = {
                        'frame_idx': frame_idx,
                        'track_id': int(track_ids[i]) if track_ids is not None else None,
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(conf),
                        'center': [float((x1 + x2) / 2), float((y1 + y2) / 2)],
                        'foot_position': [float((x1 + x2) / 2), float(y2)],  # Bottom center
                        'keypoints': keypoints[i].tolist() if keypoints is not None else None
                    }
                    
                    detections.append(detection)
        
        return detections
    
    def detect_ball(self, frame, frame_idx):
        """
        Detect ball in frame
        
        Args:
            frame (np.ndarray): Input frame
            frame_idx (int): Frame index
            
        Returns:
            dict or None: Ball detection info
        """
        if self.ball_model is None:
            return None
        
        # Run ball detection
        results = self.ball_model.predict(
            source=frame,
            conf=BALL_CONFIG["min_ball_confidence"],
            iou=INFERENCE_CONFIG["iou_threshold"],
            imgsz=640,
            classes=None,  # Detect all classes, filter later
            verbose=False
        )
        
        if results and len(results) > 0:
            result = results[0]
            
            if result.boxes is not None:
                boxes = result.boxes.data.cpu().numpy()
                
                # Look for ball-like detections (small, round objects)
                ball_candidates = []
                for box in boxes:
                    x1, y1, x2, y2, conf, cls = box
                    
                    # Filter by size and aspect ratio for ball-like objects
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = width / height if height > 0 else 1
                    area = width * height
                    
                    # Ball filtering criteria
                    if (0.5 <= aspect_ratio <= 2.0 and  # Roughly circular
                        10 <= width <= 100 and           # Reasonable size
                        10 <= height <= 100 and
                        area < 5000):                     # Not too large
                        
                        ball_candidates.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': float(conf),
                            'center': [float((x1 + x2) / 2), float((y1 + y2) / 2)],
                            'area': float(area),
                            'class': int(cls)
                        })
                
                # Select best candidate (highest confidence)
                if ball_candidates:
                    best_ball = max(ball_candidates, key=lambda x: x['confidence'])
                    best_ball['frame_idx'] = frame_idx
                    return best_ball
        
        return None
    
    def detect_court_keypoints(self, frame):
        """
        Detect court keypoints (only on first frame since camera is fixed)
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            np.ndarray or None: Court keypoints
        """
        if self.court_model is None:
            self.logger.warning("Court model not available")
            return None
        
        # This is a placeholder - implement actual court keypoint detection
        # based on your trained court model
        
        # For now, return sample keypoints
        h, w = frame.shape[:2]
        sample_keypoints = np.array([
            [w*0.1, h*0.1],   # Baseline corners
            [w*0.9, h*0.1],
            [w*0.1, h*0.9],
            [w*0.9, h*0.9],
            [w*0.3, h*0.2],   # Service lines
            [w*0.7, h*0.2],
            [w*0.3, h*0.8],
            [w*0.7, h*0.8],
            [w*0.5, h*0.45],  # Net
            [w*0.5, h*0.55],
            [w*0.05, h*0.5],  # Sidelines
            [w*0.95, h*0.5],
            [w*0.5, h*0.3],   # Center lines
            [w*0.5, h*0.7],
        ])
        
        self.logger.info("Using sample court keypoints (replace with actual detection)")
        return sample_keypoints
    
    def interpolate_ball_positions(self, ball_detections):
        """
        Interpolate missing ball positions using pandas
        
        Args:
            ball_detections (list): List of ball detections
            
        Returns:
            pd.DataFrame: Interpolated ball positions
        """
        if not ball_detections:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(ball_detections)
        df = df.set_index('frame_idx').sort_index()
        
        # Create full frame range
        max_frame = df.index.max()
        full_range = pd.RangeIndex(start=0, stop=max_frame+1, name='frame_idx')
        df = df.reindex(full_range)
        
        # Interpolate center positions
        if 'center' in df.columns:
            # Extract x and y coordinates
            centers = pd.DataFrame(df['center'].tolist(), index=df.index, columns=['x', 'y'])
            
            # Interpolate with limit to avoid long gaps
            centers_interpolated = centers.interpolate(
                method='linear',
                limit=BALL_CONFIG["ball_interpolation_max_gap"],
                limit_area='inside'
            )
            
            # Convert back to list format
            df['center_interpolated'] = centers_interpolated.apply(
                lambda row: [row['x'], row['y']] if pd.notna(row['x']) else None, axis=1
            )
        
        # Mark interpolated vs detected points
        df['is_interpolated'] = df['confidence'].isna()
        
        self.logger.info(f"Ball interpolation: {len(ball_detections)} detections -> {df['center_interpolated'].notna().sum()} positions")
        
        return df
    
    def choose_and_filter_players(self, player_detections, court_keypoints=None):
        """
        Filter players based on proximity to court and tracking consistency
        
        Args:
            player_detections (list): All player detections
            court_keypoints (np.ndarray): Court keypoints for filtering
            
        Returns:
            list: Filtered player detections
        """
        if not player_detections:
            return []
        
        # Convert to DataFrame for easier processing
        df = pd.DataFrame(player_detections)
        
        # Group by track_id
        if 'track_id' in df.columns:
            track_groups = df.groupby('track_id')
            
            # Filter tracks by minimum duration and consistency
            valid_tracks = []
            for track_id, group in track_groups:
                if track_id is None:
                    continue
                
                # Check track duration
                if len(group) >= 10:  # At least 10 detections
                    # Check tracking consistency (not too much jumping)
                    centers = np.array([det for det in group['center']])
                    if len(centers) > 1:
                        distances = np.sqrt(np.sum(np.diff(centers, axis=0)**2, axis=1))
                        avg_movement = np.mean(distances)
                        
                        # Filter out erratic tracks
                        if avg_movement < 50:  # pixels per frame
                            valid_tracks.extend(group.to_dict('records'))
        else:
            # No tracking info available, use all detections
            valid_tracks = player_detections
        
        # Limit to max players per side
        if len(valid_tracks) > PLAYER_CONFIG["max_players_per_side"] * 2:
            # Sort by confidence and take top N
            valid_tracks = sorted(
                valid_tracks, 
                key=lambda x: x['confidence'], 
                reverse=True
            )[:PLAYER_CONFIG["max_players_per_side"] * 2]
        
        self.logger.info(f"Player filtering: {len(player_detections)} -> {len(valid_tracks)} detections")
        
        return valid_tracks
    
    def process_video(self, video_path, output_dir=None, save_stubs=True):
        """
        Process video file for padel analysis
        
        Args:
            video_path (Path): Path to input video
            output_dir (Path): Output directory for results
            save_stubs (bool): Save detection stubs for faster iteration
            
        Returns:
            dict: Processing results
        """
        self.logger.info(f"Processing video: {video_path}")
        
        if output_dir is None:
            output_dir = OUTPUTS_DIR / "processed_videos"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        
        self.logger.info(f"Video properties: {total_frames} frames, {self.fps} FPS")
        
        # Reset detections
        self.player_detections = []
        self.ball_detections = []
        self.court_keypoints = None
        
        frame_idx = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every nth frame if specified
                if frame_idx % VIDEO_CONFIG.get("frame_skip", 1) == 0:
                    
                    # Detect court keypoints (only first frame)
                    if frame_idx == 0:
                        self.court_keypoints = self.detect_court_keypoints(frame)
                    
                    # Detect players and poses
                    player_dets = self.detect_players_and_poses(frame, frame_idx)
                    self.player_detections.extend(player_dets)
                    
                    # Detect ball
                    ball_det = self.detect_ball(frame, frame_idx)
                    if ball_det:
                        self.ball_detections.append(ball_det)
                    
                    # Progress logging
                    if frame_idx % 100 == 0:
                        progress = frame_idx / total_frames * 100
                        self.logger.info(f"Processing: {progress:.1f}% ({frame_idx}/{total_frames})")
                
                frame_idx += 1
                
                # Limit processing if specified
                if VIDEO_CONFIG.get("max_frames") and frame_idx >= VIDEO_CONFIG["max_frames"]:
                    break
        
        finally:
            cap.release()
        
        self.logger.info("Video processing completed")
        
        # Post-processing
        results = self.post_process_detections()
        
        # Save results
        if save_stubs:
            self.save_detection_stubs(output_dir)
        
        return results
    
    def post_process_detections(self):
        """
        Post-process detections for analysis
        
        Returns:
            dict: Processed results
        """
        self.logger.info("Post-processing detections...")
        
        # Filter players
        filtered_players = self.choose_and_filter_players(
            self.player_detections, self.court_keypoints
        )
        
        # Interpolate ball positions  
        ball_df = self.interpolate_ball_positions(self.ball_detections)
        
        results = {
            'player_detections': filtered_players,
            'ball_detections': self.ball_detections,
            'ball_positions': ball_df,
            'court_keypoints': self.court_keypoints.tolist() if self.court_keypoints is not None else None,
            'frame_count': self.frame_count,
            'fps': self.fps,
            'processing_stats': {
                'total_player_detections': len(self.player_detections),
                'filtered_player_detections': len(filtered_players),
                'ball_detections': len(self.ball_detections),
                'interpolated_ball_positions': len(ball_df) if not ball_df.empty else 0
            }
        }
        
        self.logger.info(f"Post-processing complete: {results['processing_stats']}")
        
        return results
    
    def save_detection_stubs(self, output_dir):
        """
        Save detection stubs for faster iteration
        
        Args:
            output_dir (Path): Output directory
        """
        stubs_dir = output_dir.parent / "tracker_stubs"
        stubs_dir.mkdir(parents=True, exist_ok=True)
        
        # Save player detections
        player_stub_path = stubs_dir / "player_detections.pkl"
        with open(player_stub_path, 'wb') as f:
            pickle.dump(self.player_detections, f)
        
        # Save ball detections
        ball_stub_path = stubs_dir / "ball_detections.pkl"
        with open(ball_stub_path, 'wb') as f:
            pickle.dump(self.ball_detections, f)
        
        # Save court keypoints
        if self.court_keypoints is not None:
            court_stub_path = stubs_dir / "court_keypoints.pkl"
            with open(court_stub_path, 'wb') as f:
                pickle.dump(self.court_keypoints, f)
        
        self.logger.info(f"Detection stubs saved to: {stubs_dir}")

def load_detection_stubs(stubs_dir):
    """
    Load previously saved detection stubs
    
    Args:
        stubs_dir (Path): Directory containing stubs
        
    Returns:
        dict: Loaded detections
    """
    logger = logging.getLogger(__name__)
    
    stubs = {}
    
    # Load player detections
    player_stub_path = stubs_dir / "player_detections.pkl"
    if player_stub_path.exists():
        with open(player_stub_path, 'rb') as f:
            stubs['player_detections'] = pickle.load(f)
        logger.info(f"Loaded {len(stubs['player_detections'])} player detections")
    
    # Load ball detections
    ball_stub_path = stubs_dir / "ball_detections.pkl"
    if ball_stub_path.exists():
        with open(ball_stub_path, 'rb') as f:
            stubs['ball_detections'] = pickle.load(f)
        logger.info(f"Loaded {len(stubs['ball_detections'])} ball detections")
    
    # Load court keypoints
    court_stub_path = stubs_dir / "court_keypoints.pkl"
    if court_stub_path.exists():
        with open(court_stub_path, 'rb') as f:
            stubs['court_keypoints'] = pickle.load(f)
        logger.info("Loaded court keypoints")
    
    return stubs

def main():
    """Main function for batch video processing"""
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Video path (update with your video file)
        video_path = Path("sample_padel_video.mp4")  # Replace with actual video
        
        if not video_path.exists():
            logger.error(f"Video file not found: {video_path}")
            logger.info("Please provide a valid padel video file")
            return False
        
        # Check if we should use existing stubs
        stubs_dir = OUTPUTS_DIR / "tracker_stubs"
        use_stubs = False
        
        if stubs_dir.exists() and any(stubs_dir.glob("*.pkl")):
            response = input("Existing detection stubs found. Use them? (y/n): ")
            use_stubs = response.lower() == 'y'
        
        if use_stubs:
            logger.info("Loading existing detection stubs...")
            stubs = load_detection_stubs(stubs_dir)
            
            # Process stubs for analysis
            processor = VideoProcessor()
            processor.player_detections = stubs.get('player_detections', [])
            processor.ball_detections = stubs.get('ball_detections', [])
            processor.court_keypoints = stubs.get('court_keypoints', None)
            
            results = processor.post_process_detections()
            
        else:
            # Process video from scratch
            logger.info("Processing video from scratch...")
            processor = VideoProcessor()
            results = processor.process_video(video_path, save_stubs=True)
        
        # Save results
        results_path = OUTPUTS_DIR / "inference_results" / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = results.copy()
        if 'ball_positions' in json_results and not json_results['ball_positions'].empty:
            json_results['ball_positions'] = json_results['ball_positions'].to_dict()
        
        with open(results_path, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        logger.info(f"Results saved to: {results_path}")
        logger.info("=== Batch Processing Complete ===")
        logger.info("Next steps:")
        logger.info("1. Run analysis scripts to analyze player movement and ball shots")
        logger.info("2. Generate visualizations with mini-court display")
        logger.info("3. Create output video with annotations")
        
        return True
        
    except Exception as e:
        logger.error(f"Batch processing failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)