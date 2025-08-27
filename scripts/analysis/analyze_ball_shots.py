#!/usr/bin/env python3
"""
Analyze ball shots and detect shot patterns in padel video
Detects ball hits, calculates speed, trajectory, and identifies which player hit the ball
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from scipy import signal
from scipy.spatial.distance import euclidean

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import ANALYSIS_CONFIG, BALL_CONFIG, OUTPUTS_DIR

def detect_ball_hits(ball_positions_df, velocity_threshold=2.0):
    """
    Detect ball hit frames based on velocity changes
    
    Args:
        ball_positions_df (pd.DataFrame): Ball positions with interpolation
        velocity_threshold (float): Minimum velocity change to detect hit
        
    Returns:
        list: Frame indices where ball hits occurred
    """
    if ball_positions_df.empty:
        return []
    
    # Calculate velocity
    positions = np.array([pos for pos in ball_positions_df['center_interpolated'].dropna()])
    
    if len(positions) < 3:
        return []
    
    # Calculate frame-to-frame distances (velocity proxy)
    distances = [euclidean(positions[i], positions[i-1]) for i in range(1, len(positions))]
    
    # Smooth the distance signal
    if len(distances) > 5:
        smoothed = signal.savgol_filter(distances, min(5, len(distances)//2*2+1), 3)
        
        # Find peaks in distance changes (acceleration/deceleration)
        peaks, _ = signal.find_peaks(smoothed, height=velocity_threshold, distance=10)
        
        # Convert back to frame indices
        valid_frames = ball_positions_df[ball_positions_df['center_interpolated'].notna()].index.tolist()
        hit_frames = [valid_frames[peak+1] for peak in peaks if peak+1 < len(valid_frames)]
        
        return hit_frames
    
    return []

def identify_hitting_player(hit_frame, ball_position, player_detections, max_distance=100):
    """
    Identify which player hit the ball at a specific frame
    
    Args:
        hit_frame (int): Frame where hit occurred
        ball_position (list): Ball position [x, y]
        player_detections (list): All player detections
        max_distance (float): Maximum distance to consider player as hitter
        
    Returns:
        dict or None: Player detection who hit the ball
    """
    # Find players in nearby frames
    nearby_players = [
        det for det in player_detections 
        if abs(det['frame_idx'] - hit_frame) <= 2  # Within 2 frames
    ]
    
    if not nearby_players:
        return None
    
    # Find closest player to ball position
    closest_player = None
    min_distance = float('inf')
    
    for player in nearby_players:
        # Use foot position for distance calculation
        foot_pos = player.get('foot_position', player['center'])
        distance = euclidean(ball_position, foot_pos)
        
        if distance < min_distance and distance < max_distance:
            min_distance = distance
            closest_player = player
    
    return closest_player

def calculate_ball_speed(positions, fps=30, window=3):
    """
    Calculate ball speed over time
    
    Args:
        positions (list): List of [x, y] positions
        fps (float): Video frame rate
        window (int): Smoothing window size
        
    Returns:
        list: Speeds in pixels per second
    """
    if len(positions) < 2:
        return []
    
    speeds = []
    for i in range(1, len(positions)):
        distance = euclidean(positions[i], positions[i-1])
        speed = distance * fps  # pixels per second
        speeds.append(speed)
    
    # Smooth speeds
    if len(speeds) > window:
        smoothed = signal.savgol_filter(speeds, min(window, len(speeds)//2*2+1), 2)
        return smoothed.tolist()
    
    return speeds

def analyze_shot_patterns(hits_data):
    """
    Analyze patterns in shot data
    
    Args:
        hits_data (list): List of shot analysis results
        
    Returns:
        dict: Pattern analysis results
    """
    if not hits_data:
        return {}
    
    df = pd.DataFrame(hits_data)
    
    analysis = {
        'total_shots': len(hits_data),
        'avg_speed': df['speed'].mean() if 'speed' in df else 0,
        'max_speed': df['speed'].max() if 'speed' in df else 0,
        'shots_per_player': df['player_id'].value_counts().to_dict() if 'player_id' in df else {},
        'rally_lengths': [],  # Could calculate rally durations
        'shot_locations': df[['ball_x', 'ball_y']].values.tolist() if 'ball_x' in df else []
    }
    
    return analysis

def main():
    """Main function to analyze ball shots"""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting ball shot analysis...")
    
    # Load detection data (from batch inference)
    stubs_dir = OUTPUTS_DIR / "tracker_stubs"
    results_file = OUTPUTS_DIR / "inference_results" / "latest_results.json"
    
    try:
        # Load results
        if results_file.exists():
            with open(results_file, 'r') as f:
                results = json.load(f)
        else:
            logger.error(f"Results file not found: {results_file}")
            return False
        
        ball_positions = results.get('ball_positions', {})
        player_detections = results.get('player_detections', [])
        
        if not ball_positions:
            logger.error("No ball position data found")
            return False
        
        # Convert ball positions to DataFrame
        ball_df = pd.DataFrame.from_dict(ball_positions, orient='index')
        
        # Detect hits
        hit_frames = detect_ball_hits(ball_df, ANALYSIS_CONFIG['shot_detection_velocity_threshold'])
        logger.info(f"Detected {len(hit_frames)} potential ball hits")
        
        # Analyze each hit
        hits_analysis = []
        
        for hit_frame in hit_frames:
            if hit_frame in ball_df.index:
                ball_pos = ball_df.loc[hit_frame, 'center_interpolated']
                if ball_pos:
                    # Find hitting player
                    hitting_player = identify_hitting_player(
                        hit_frame, ball_pos, player_detections
                    )
                    
                    hit_analysis = {
                        'frame': hit_frame,
                        'ball_position': ball_pos,
                        'player_id': hitting_player['track_id'] if hitting_player else None,
                        'timestamp': hit_frame / results.get('fps', 30)
                    }
                    
                    hits_analysis.append(hit_analysis)
        
        # Calculate speeds
        valid_positions = [pos for pos in ball_df['center_interpolated'].dropna()]
        if valid_positions:
            speeds = calculate_ball_speed(valid_positions, results.get('fps', 30))
            logger.info(f"Average ball speed: {np.mean(speeds):.1f} pixels/second")
        
        # Pattern analysis
        patterns = analyze_shot_patterns(hits_analysis)
        
        # Save results
        output_file = OUTPUTS_DIR / "analysis_results" / "shot_analysis.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        final_results = {
            'hits': hits_analysis,
            'patterns': patterns,
            'summary': {
                'total_hits': len(hits_analysis),
                'analysis_frames': len(ball_df),
                'detection_rate': len(hit_frames) / max(1, len(ball_df)) * 100
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        logger.info(f"Shot analysis completed: {output_file}")
        return True
        
    except Exception as e:
        logger.error(f"Shot analysis failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)