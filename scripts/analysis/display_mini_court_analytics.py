#!/usr/bin/env python3
"""
Display mini-court analytics visualization
Creates mini-court overlay showing player positions, ball trajectory, and statistics
"""

import sys
import cv2
import numpy as np
import json
from pathlib import Path
import logging

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import MINI_COURT_CONFIG, COLORS, OUTPUTS_DIR

def create_mini_court_background():
    """
    Create mini-court background template
    
    Returns:
        np.ndarray: Mini-court background image
    """
    width = MINI_COURT_CONFIG["width"]
    height = MINI_COURT_CONFIG["height"]
    bg_color = MINI_COURT_CONFIG["background_color"]
    line_color = MINI_COURT_CONFIG["line_color"]
    thickness = MINI_COURT_CONFIG["line_thickness"]
    
    # Create background
    court = np.full((height, width, 3), bg_color, dtype=np.uint8)
    
    # Draw court lines
    # Outer boundaries
    cv2.rectangle(court, (10, 10), (width-10, height-10), line_color, thickness)
    
    # Center line
    center_y = height // 2
    cv2.line(court, (10, center_y), (width-10, center_y), line_color, thickness)
    
    # Service boxes
    service_y1 = int(height * 0.25)
    service_y2 = int(height * 0.75)
    center_x = width // 2
    
    cv2.line(court, (10, service_y1), (width-10, service_y1), line_color, thickness)
    cv2.line(court, (10, service_y2), (width-10, service_y2), line_color, thickness)
    cv2.line(court, (center_x, service_y1), (center_x, service_y2), line_color, thickness)
    
    return court

def draw_player_on_mini_court(court, position, player_id, color, stats=None):
    """
    Draw player on mini-court
    
    Args:
        court (np.ndarray): Mini-court image
        position (tuple): (x, y) position on mini-court
        player_id (int): Player track ID
        color (tuple): Player color
        stats (dict): Player statistics to display
    """
    x, y = int(position[0]), int(position[1])
    radius = MINI_COURT_CONFIG["player_radius"]
    
    # Draw player circle
    cv2.circle(court, (x, y), radius, color, -1)
    cv2.circle(court, (x, y), radius, (255, 255, 255), 1)
    
    # Draw player ID
    cv2.putText(court, str(player_id), (x-5, y+5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Draw stats if provided
    if stats:
        speed = stats.get('current_speed', 0)
        if speed > 0:
            cv2.putText(court, f"{speed:.1f}", (x+10, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

def convert_to_mini_court_coordinates(real_pos, image_size, court_keypoints=None):
    """
    Convert real court position to mini-court coordinates
    
    Args:
        real_pos (tuple): Real position (x, y) in image
        image_size (tuple): Original image size (width, height)
        court_keypoints (np.ndarray): Court reference points
        
    Returns:
        tuple: Mini-court coordinates
    """
    img_width, img_height = image_size
    court_width = MINI_COURT_CONFIG["width"]
    court_height = MINI_COURT_CONFIG["height"]
    
    # Simple proportional mapping (can be improved with court keypoints)
    mini_x = int((real_pos[0] / img_width) * (court_width - 20) + 10)
    mini_y = int((real_pos[1] / img_height) * (court_height - 20) + 10)
    
    return (mini_x, mini_y)

def create_analytics_display(player_stats, ball_stats):
    """
    Create statistics display panel
    
    Args:
        player_stats (dict): Player statistics
        ball_stats (dict): Ball statistics
        
    Returns:
        np.ndarray: Statistics display image
    """
    panel_width = 300
    panel_height = 400
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    
    # Title
    cv2.putText(panel, "Match Statistics", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    y_offset = 60
    line_height = 25
    
    # Player statistics
    if player_stats:
        cv2.putText(panel, "Players:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y_offset += line_height
        
        for player_id, stats in player_stats.items():
            speed = stats.get('average_speed', 0)
            activity = stats.get('activity_level', 'Unknown')
            
            cv2.putText(panel, f"P{player_id}: {activity}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_offset += 20
            
            cv2.putText(panel, f"Speed: {speed:.1f}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += line_height
    
    # Ball statistics
    if ball_stats:
        y_offset += 10
        cv2.putText(panel, "Ball:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y_offset += line_height
        
        hits = ball_stats.get('total_hits', 0)
        avg_speed = ball_stats.get('average_speed', 0)
        
        cv2.putText(panel, f"Hits: {hits}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y_offset += 20
        
        cv2.putText(panel, f"Avg Speed: {avg_speed:.1f}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return panel

def overlay_mini_court_on_frame(frame, mini_court, position=None):
    """
    Overlay mini-court on main frame
    
    Args:
        frame (np.ndarray): Main video frame
        mini_court (np.ndarray): Mini-court visualization
        position (tuple): Position to place mini-court
        
    Returns:
        np.ndarray: Frame with mini-court overlay
    """
    if position is None:
        position = MINI_COURT_CONFIG["position"]
    
    x, y = position
    h, w = mini_court.shape[:2]
    
    # Ensure overlay fits in frame
    if x + w > frame.shape[1] or y + h > frame.shape[0]:
        return frame
    
    # Create alpha blending
    alpha = 0.8
    overlay = frame[y:y+h, x:x+w]
    blended = cv2.addWeighted(overlay, 1-alpha, mini_court, alpha, 0)
    
    # Place blended region back
    result = frame.copy()
    result[y:y+h, x:x+w] = blended
    
    # Add border
    cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 255), 2)
    
    return result

def process_video_with_mini_court(input_video_path, output_video_path, analysis_data):
    """
    Process video and add mini-court analytics overlay
    
    Args:
        input_video_path (Path): Input video path
        output_video_path (Path): Output video path
        analysis_data (dict): Analysis results data
    """
    logger = logging.getLogger(__name__)
    
    # Open video
    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    # Create mini-court background
    mini_court_bg = create_mini_court_background()
    
    # Load analysis data
    player_detections = analysis_data.get('player_detections', [])
    movement_analysis = analysis_data.get('player_movement', {})
    shot_analysis = analysis_data.get('shot_analysis', {})\n    \n    logger.info(f\"Processing {total_frames} frames with mini-court overlay...\")\n    \n    frame_idx = 0\n    \n    try:\n        while True:\n            ret, frame = cap.read()\n            if not ret:\n                break\n            \n            # Create mini-court for this frame\n            mini_court = mini_court_bg.copy()\n            \n            # Get current frame detections\n            current_players = [\n                det for det in player_detections \n                if det.get('frame_idx') == frame_idx\n            ]\n            \n            # Draw players on mini-court\n            player_colors = MINI_COURT_CONFIG[\"player_colors\"]\n            for i, player in enumerate(current_players):\n                track_id = player.get('track_id')\n                if track_id is not None:\n                    # Convert position to mini-court coordinates\n                    real_pos = player['center']\n                    mini_pos = convert_to_mini_court_coordinates(\n                        real_pos, (width, height)\n                    )\n                    \n                    # Get player color\n                    color = player_colors[i % len(player_colors)]\n                    \n                    # Get player stats\n                    player_stats = movement_analysis.get(str(track_id), {})\n                    \n                    # Draw player\n                    draw_player_on_mini_court(\n                        mini_court, mini_pos, track_id, color, player_stats\n                    )\n            \n            # Create statistics panel\n            stats_panel = create_analytics_display(\n                movement_analysis, shot_analysis.get('patterns', {})\n            )\n            \n            # Combine mini-court and stats\n            combined_overlay = np.hstack([mini_court, stats_panel])\n            \n            # Overlay on main frame\n            result_frame = overlay_mini_court_on_frame(frame, combined_overlay)\n            \n            # Write frame\n            out.write(result_frame)\n            \n            # Progress update\n            if frame_idx % 100 == 0:\n                progress = (frame_idx / total_frames) * 100\n                logger.info(f\"Processing: {progress:.1f}%\")\n            \n            frame_idx += 1\n    \n    finally:\n        cap.release()\n        out.release()\n    \n    logger.info(f\"Video processing completed: {output_video_path}\")\n\ndef main():\n    \"\"\"Main function for mini-court analytics display\"\"\"\n    logging.basicConfig(level=logging.INFO)\n    logger = logging.getLogger(__name__)\n    \n    logger.info(\"Starting mini-court analytics display...\")\n    \n    try:\n        # Load analysis results\n        movement_file = OUTPUTS_DIR / \"analysis_results\" / \"movement_analysis.json\"\n        shot_file = OUTPUTS_DIR / \"analysis_results\" / \"shot_analysis.json\"\n        inference_file = OUTPUTS_DIR / \"inference_results\" / \"latest_results.json\"\n        \n        analysis_data = {}\n        \n        # Load movement analysis\n        if movement_file.exists():\n            with open(movement_file, 'r') as f:\n                movement_data = json.load(f)\n                analysis_data.update(movement_data)\n        \n        # Load shot analysis\n        if shot_file.exists():\n            with open(shot_file, 'r') as f:\n                shot_data = json.load(f)\n                analysis_data['shot_analysis'] = shot_data\n        \n        # Load inference results\n        if inference_file.exists():\n            with open(inference_file, 'r') as f:\n                inference_data = json.load(f)\n                analysis_data.update(inference_data)\n        \n        if not analysis_data:\n            logger.error(\"No analysis data found\")\n            return False\n        \n        # Input and output video paths\n        input_video = Path(\"input_video.mp4\")  # Replace with actual path\n        output_video = OUTPUTS_DIR / \"processed_videos\" / \"padel_analysis_with_mini_court.mp4\"\n        output_video.parent.mkdir(parents=True, exist_ok=True)\n        \n        if not input_video.exists():\n            logger.error(f\"Input video not found: {input_video}\")\n            logger.info(\"Please provide input video path\")\n            return False\n        \n        # Process video\n        process_video_with_mini_court(input_video, output_video, analysis_data)\n        \n        logger.info(\"Mini-court analytics display completed successfully\")\n        return True\n        \n    except Exception as e:\n        logger.error(f\"Mini-court display failed: {e}\")\n        return False\n\nif __name__ == \"__main__\":\n    success = main()\n    sys.exit(0 if success else 1)