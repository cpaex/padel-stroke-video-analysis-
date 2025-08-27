"""
Real-time inference for padel video analysis
Processes live video streams or webcam input for real-time padel analysis
"""

import sys
import cv2
import numpy as np
import torch
import time
from pathlib import Path
from collections import deque
import logging

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import (
    CUSTOM_MODELS, INFERENCE_CONFIG, TRACKING_CONFIG,
    BALL_CONFIG, PLAYER_CONFIG, VIDEO_CONFIG, COLORS
)

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics not installed. Install with: pip install ultralytics")
    sys.exit(1)

class RealTimePadelAnalyzer:
    """
    Real-time padel video analysis system
    """
    
    def __init__(self, webcam_index=0):
        """
        Initialize real-time analyzer
        
        Args:
            webcam_index (int): Webcam device index
        """
        self.logger = logging.getLogger(__name__)
        
        # Video capture
        self.webcam_index = webcam_index
        self.cap = None
        
        # Models
        self.pose_model = None
        self.ball_model = None
        
        # Tracking data
        self.player_tracks = {}  # track_id -> track_data
        self.ball_positions = deque(maxlen=30)  # Last 30 ball positions
        self.court_keypoints = None
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.processing_times = deque(maxlen=30)
        
        # Display settings
        self.display_width = 1280
        self.display_height = 720
        self.show_trails = True
        self.show_stats = True
        
        self.load_models()
    
    def load_models(self):
        """Load trained models for real-time inference"""
        self.logger.info("Loading models for real-time inference...")
        
        # Load pose model
        pose_model_path = CUSTOM_MODELS["player_pose"]
        if pose_model_path.exists():
            self.pose_model = YOLO(str(pose_model_path))
            self.logger.info(f"Pose model loaded: {pose_model_path}")
        else:
            self.pose_model = YOLO("yolo11n-pose.pt")
            self.logger.info("Using pre-trained pose model")
        
        # Load ball detection model  
        ball_model_path = CUSTOM_MODELS["ball_detector"]
        if ball_model_path.exists():
            self.ball_model = YOLO(str(ball_model_path))
            self.logger.info(f"Ball model loaded: {ball_model_path}")
        else:
            self.ball_model = YOLO("yolov8n.pt")
            self.logger.info("Using pre-trained detection model for ball")
    
    def initialize_camera(self):
        """Initialize camera capture"""
        self.logger.info(f"Initializing camera {self.webcam_index}...")
        
        self.cap = cv2.VideoCapture(self.webcam_index)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.webcam_index}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.display_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.display_height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get actual properties
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        
        self.logger.info(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps} FPS")
        
        return True
    
    def detect_players_realtime(self, frame):
        """
        Real-time player detection and tracking
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            list: Player detections
        """
        if self.pose_model is None:
            return []
        
        # Run tracking with lower confidence for real-time
        results = self.pose_model.track(
            source=frame,
            persist=True,
            tracker=TRACKING_CONFIG["tracker"],
            conf=max(0.3, INFERENCE_CONFIG["conf_threshold"] - 0.2),  # Lower conf for real-time
            iou=INFERENCE_CONFIG["iou_threshold"],
            imgsz=416,  # Smaller image size for speed
            classes=[0],  # Person class only
            verbose=False,
            device='0' if torch.cuda.is_available() else 'cpu'
        )
        
        detections = []
        
        if results and len(results) > 0:
            result = results[0]
            
            if result.boxes is not None:
                boxes = result.boxes.data.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy() if result.boxes.id is not None else None
                keypoints = result.keypoints.data.cpu().numpy() if result.keypoints is not None else None
                
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2, conf, cls = box
                    
                    track_id = int(track_ids[i]) if track_ids is not None else None
                    
                    detection = {
                        'track_id': track_id,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf),
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                        'keypoints': keypoints[i] if keypoints is not None else None
                    }
                    
                    detections.append(detection)
                    
                    # Update track history
                    if track_id is not None:
                        if track_id not in self.player_tracks:
                            self.player_tracks[track_id] = {
                                'positions': deque(maxlen=50),
                                'last_seen': time.time(),
                                'color': self.get_track_color(track_id)
                            }
                        
                        self.player_tracks[track_id]['positions'].append(detection['center'])
                        self.player_tracks[track_id]['last_seen'] = time.time()
        
        # Clean up old tracks
        current_time = time.time()
        track_ids_to_remove = [
            tid for tid, track in self.player_tracks.items()
            if current_time - track['last_seen'] > 2.0  # Remove tracks not seen for 2 seconds
        ]
        
        for tid in track_ids_to_remove:
            del self.player_tracks[tid]
        
        return detections
    
    def detect_ball_realtime(self, frame):
        """
        Real-time ball detection
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            dict or None: Ball detection
        """
        if self.ball_model is None:
            return None
        
        # Run ball detection with optimized settings for speed
        results = self.ball_model.predict(
            source=frame,
            conf=max(0.1, BALL_CONFIG["min_ball_confidence"] - 0.2),
            iou=0.5,
            imgsz=416,  # Smaller for speed
            verbose=False,
            device='0' if torch.cuda.is_available() else 'cpu'
        )
        
        best_ball = None
        
        if results and len(results) > 0:
            result = results[0]
            
            if result.boxes is not None:
                boxes = result.boxes.data.cpu().numpy()
                
                ball_candidates = []
                for box in boxes:
                    x1, y1, x2, y2, conf, cls = box
                    
                    # Ball filtering for real-time (less strict)
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = width / height if height > 0 else 1
                    area = width * height
                    
                    if (0.3 <= aspect_ratio <= 3.0 and
                        5 <= width <= 150 and
                        5 <= height <= 150 and
                        area < 10000):
                        
                        ball_candidates.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                            'confidence': float(conf),
                            'area': float(area)
                        })
                
                if ball_candidates:
                    # Use temporal consistency for better ball tracking
                    if self.ball_positions:
                        last_pos = self.ball_positions[-1]['center']
                        
                        # Choose candidate closest to last known position
                        distances = [
                            np.sqrt((cand['center'][0] - last_pos[0])**2 + 
                                   (cand['center'][1] - last_pos[1])**2)
                            for cand in ball_candidates
                        ]
                        
                        if min(distances) < 100:  # Within reasonable movement
                            best_idx = distances.index(min(distances))
                            best_ball = ball_candidates[best_idx]
                    else:
                        # No history, use highest confidence
                        best_ball = max(ball_candidates, key=lambda x: x['confidence'])
        
        if best_ball:
            best_ball['timestamp'] = time.time()
            self.ball_positions.append(best_ball)
        
        return best_ball
    
    def get_track_color(self, track_id):
        """
        Get consistent color for track ID
        
        Args:
            track_id (int): Track ID
            
        Returns:
            tuple: BGR color tuple
        """
        colors = [
            (255, 0, 0),   # Blue
            (0, 255, 0),   # Green  
            (0, 0, 255),   # Red
            (255, 255, 0), # Cyan
            (255, 0, 255), # Magenta
            (0, 255, 255), # Yellow
            (128, 0, 128), # Purple
            (255, 165, 0), # Orange
        ]
        
        return colors[track_id % len(colors)]
    
    def draw_detections(self, frame, players, ball):
        """
        Draw detections and tracking info on frame
        
        Args:
            frame (np.ndarray): Input frame
            players (list): Player detections
            ball (dict): Ball detection
            
        Returns:
            np.ndarray: Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Draw player detections and tracks
        for player in players:
            bbox = player['bbox']
            track_id = player.get('track_id')
            conf = player['confidence']
            
            # Draw bounding box
            color = COLORS["player_box"]
            if track_id and track_id in self.player_tracks:
                color = self.player_tracks[track_id]['color']
            
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw track ID and confidence
            label = f"Player"
            if track_id is not None:
                label += f" #{track_id}"
            label += f" {conf:.2f}"
            
            cv2.putText(annotated_frame, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw keypoints if available
            keypoints = player.get('keypoints')
            if keypoints is not None:
                self.draw_keypoints(annotated_frame, keypoints, color)
            
            # Draw track trail
            if self.show_trails and track_id and track_id in self.player_tracks:
                positions = list(self.player_tracks[track_id]['positions'])
                if len(positions) > 1:
                    pts = np.array(positions, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(annotated_frame, [pts], False, color, 2)
        
        # Draw ball detection
        if ball:
            bbox = ball['bbox']
            center = ball['center']
            conf = ball['confidence']
            
            # Draw ball bounding box
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         COLORS["ball_box"], 2)
            
            # Draw ball center
            cv2.circle(annotated_frame, tuple(center), 3, COLORS["ball_box"], -1)
            
            # Draw confidence
            cv2.putText(annotated_frame, f"Ball {conf:.2f}", (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["ball_box"], 1)
        
        # Draw ball trail
        if self.show_trails and len(self.ball_positions) > 1:
            points = [pos['center'] for pos in list(self.ball_positions)]
            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated_frame, [pts], False, COLORS["trajectory"], 2)
        
        return annotated_frame
    
    def draw_keypoints(self, frame, keypoints, color):
        """
        Draw pose keypoints on frame
        
        Args:
            frame (np.ndarray): Frame to draw on
            keypoints (np.ndarray): Keypoint coordinates
            color (tuple): Color to use
        """
        if keypoints is None or len(keypoints) == 0:
            return
        
        # Draw keypoints
        for i, (x, y, conf) in enumerate(keypoints):
            if conf > 0.5:  # Only draw visible keypoints
                cv2.circle(frame, (int(x), int(y)), 3, color, -1)
        
        # Draw skeleton connections (simplified)
        skeleton = [
            [5, 6],   # shoulders
            [5, 7],   # left arm
            [7, 9],   # left forearm
            [6, 8],   # right arm  
            [8, 10],  # right forearm
            [11, 12], # hips
            [5, 11],  # left torso
            [6, 12],  # right torso
            [11, 13], # left thigh
            [13, 15], # left shin
            [12, 14], # right thigh
            [14, 16], # right shin
        ]
        
        for connection in skeleton:
            if len(keypoints) > max(connection):
                pt1 = keypoints[connection[0]]
                pt2 = keypoints[connection[1]]
                
                if pt1[2] > 0.5 and pt2[2] > 0.5:  # Both points visible
                    cv2.line(frame, (int(pt1[0]), int(pt1[1])), 
                            (int(pt2[0]), int(pt2[1])), color, 2)
    
    def draw_stats(self, frame):
        """
        Draw performance statistics on frame
        
        Args:
            frame (np.ndarray): Frame to draw on
        """
        if not self.show_stats:
            return
        
        # Calculate FPS
        current_fps = len(self.fps_counter) / max(1, sum(self.fps_counter))
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0
        
        # Stats text
        stats = [
            f"FPS: {current_fps:.1f}",
            f"Process: {avg_processing_time*1000:.1f}ms",
            f"Players: {len(self.player_tracks)}",
            f"Ball Trail: {len(self.ball_positions)}",
        ]
        
        # Draw stats box
        box_height = len(stats) * 25 + 20
        cv2.rectangle(frame, (10, 10), (250, box_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (250, box_height), (255, 255, 255), 2)
        
        # Draw stats text
        for i, stat in enumerate(stats):
            y = 35 + i * 25
            cv2.putText(frame, stat, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                       (255, 255, 255), 1)
    
    def process_frame(self, frame):
        """
        Process single frame for real-time analysis
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            np.ndarray: Processed frame
        """
        start_time = time.time()
        
        # Detect players
        players = self.detect_players_realtime(frame)
        
        # Detect ball
        ball = self.detect_ball_realtime(frame)
        
        # Draw detections
        annotated_frame = self.draw_detections(frame, players, ball)
        
        # Draw statistics
        self.draw_stats(annotated_frame)
        
        # Update performance metrics
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        self.fps_counter.append(processing_time)
        
        return annotated_frame
    
    def run(self, source=None, save_output=None):
        """
        Run real-time analysis
        
        Args:
            source: Video source (webcam index, video file, or None for default webcam)
            save_output (str): Path to save output video (optional)
        """
        self.logger.info("Starting real-time padel analysis...")
        
        # Initialize video source
        if source is None:
            if not self.initialize_camera():
                return False
        elif isinstance(source, (int, str)):
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                self.logger.error(f"Cannot open video source: {source}")
                return False
        else:
            self.logger.error(f"Invalid video source: {source}")
            return False
        
        # Setup video writer if saving output
        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
        
        try:
            self.logger.info("Real-time analysis started. Press 'q' to quit.")
            self.logger.info("Press 't' to toggle trails, 's' to toggle stats")
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    if isinstance(source, str):  # Video file ended
                        break
                    else:
                        self.logger.warning("Failed to read frame")
                        continue
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Save frame if recording
                if writer:
                    writer.write(processed_frame)
                
                # Display frame
                cv2.imshow('Padel Real-time Analysis', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    self.show_trails = not self.show_trails
                    self.logger.info(f"Trails {'enabled' if self.show_trails else 'disabled'}")
                elif key == ord('s'):
                    self.show_stats = not self.show_stats
                    self.logger.info(f"Stats {'enabled' if self.show_stats else 'disabled'}")
        
        finally:
            # Cleanup
            if self.cap:
                self.cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            self.logger.info("Real-time analysis stopped")
        
        return True

def main():
    """Main function for real-time analysis"""
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Configuration
        webcam_index = 0  # Default webcam
        save_output = None  # Set to filename to save output
        
        # Create analyzer
        analyzer = RealTimePadelAnalyzer(webcam_index)
        
        # Run analysis
        success = analyzer.run(source=webcam_index, save_output=save_output)
        
        if success:
            logger.info("Real-time analysis completed successfully")
        else:
            logger.error("Real-time analysis failed")
        
        return success
        
    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        return True
    except Exception as e:
        logger.error(f"Real-time analysis failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)