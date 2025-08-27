#!/usr/bin/env python3
"""
Analyze player movement patterns and calculate statistics
Tracks player coverage, speed, and movement patterns during padel gameplay
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from scipy.spatial.distance import euclidean

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import ANALYSIS_CONFIG, PLAYER_CONFIG, OUTPUTS_DIR, COURT_DIMENSIONS

def calculate_player_speed(track_positions, fps=30, smoothing_window=5):
    """
    Calculate player movement speed over time
    
    Args:
        track_positions (list): List of [x, y] positions
        fps (float): Video frame rate
        smoothing_window (int): Smoothing window for speed calculation
        
    Returns:
        list: Speeds in pixels per second
    """
    if len(track_positions) < 2:
        return []
    
    speeds = []
    for i in range(1, len(track_positions)):
        distance = euclidean(track_positions[i], track_positions[i-1])
        speed = distance * fps
        speeds.append(speed)
    
    # Apply moving average smoothing
    if len(speeds) >= smoothing_window:
        smoothed_speeds = []
        for i in range(len(speeds)):
            start_idx = max(0, i - smoothing_window//2)
            end_idx = min(len(speeds), i + smoothing_window//2 + 1)
            avg_speed = np.mean(speeds[start_idx:end_idx])
            smoothed_speeds.append(avg_speed)
        return smoothed_speeds
    
    return speeds

def calculate_court_coverage(positions, court_keypoints=None):
    """
    Calculate area coverage by player on court
    
    Args:
        positions (list): Player positions
        court_keypoints (np.ndarray): Court reference points
        
    Returns:
        dict: Coverage statistics
    """
    if len(positions) < 2:
        return {'coverage_area': 0, 'unique_positions': 0}
    
    # Convert to numpy array
    pos_array = np.array(positions)
    
    # Calculate bounding box of movement
    min_x, min_y = pos_array.min(axis=0)
    max_x, max_y = pos_array.max(axis=0)
    
    coverage_area = (max_x - min_x) * (max_y - min_y)
    
    # Count unique grid positions (discretized movement)
    grid_size = ANALYSIS_CONFIG.get('player_coverage_grid_size', 20)
    grid_positions = set()
    
    for x, y in positions:
        grid_x = int(x // grid_size)
        grid_y = int(y // grid_size)
        grid_positions.add((grid_x, grid_y))
    
    return {
        'coverage_area': float(coverage_area),
        'unique_positions': len(grid_positions),
        'movement_bounds': {
            'min_x': float(min_x), 'max_x': float(max_x),
            'min_y': float(min_y), 'max_y': float(max_y)
        }
    }

def analyze_movement_patterns(player_detections):
    """
    Analyze movement patterns for all tracked players
    
    Args:
        player_detections (list): All player detection data
        
    Returns:
        dict: Movement analysis for each player
    """
    # Group detections by player track_id
    player_tracks = {}
    for detection in player_detections:
        track_id = detection.get('track_id')
        if track_id is not None:
            if track_id not in player_tracks:
                player_tracks[track_id] = []
            player_tracks[track_id].append(detection)
    
    analysis_results = {}
    
    for track_id, detections in player_tracks.items():
        if len(detections) < 10:  # Skip short tracks
            continue
        
        # Sort by frame index
        detections.sort(key=lambda x: x['frame_idx'])
        
        # Extract positions
        positions = [det['center'] for det in detections]
        foot_positions = [det.get('foot_position', det['center']) for det in detections]
        
        # Calculate statistics
        speeds = calculate_player_speed(positions)
        coverage = calculate_court_coverage(foot_positions)
        
        # Calculate total distance
        total_distance = sum(euclidean(positions[i], positions[i-1]) 
                           for i in range(1, len(positions)))
        
        # Time analysis
        first_frame = detections[0]['frame_idx']
        last_frame = detections[-1]['frame_idx']
        track_duration = last_frame - first_frame
        
        analysis_results[track_id] = {
            'total_detections': len(detections),
            'track_duration_frames': track_duration,
            'total_distance_pixels': float(total_distance),
            'average_speed': float(np.mean(speeds)) if speeds else 0,
            'max_speed': float(np.max(speeds)) if speeds else 0,
            'coverage': coverage,
            'first_appearance': first_frame,
            'last_appearance': last_frame,
            'position_history': positions[:100]  # Limit for JSON serialization
        }
    
    return analysis_results

def classify_player_activity(movement_stats):
    """
    Classify player activity level based on movement statistics
    
    Args:
        movement_stats (dict): Player movement statistics
        
    Returns:
        str: Activity classification
    """
    avg_speed = movement_stats.get('average_speed', 0)
    coverage = movement_stats.get('coverage', {}).get('unique_positions', 0)
    
    if avg_speed > 30 and coverage > 50:
        return 'Very Active'
    elif avg_speed > 20 and coverage > 30:
        return 'Active'
    elif avg_speed > 10 and coverage > 15:
        return 'Moderate'
    else:
        return 'Low Activity'

def generate_player_heatmap_data(positions, image_width=1280, image_height=720):
    """
    Generate heatmap data for player positions
    
    Args:
        positions (list): Player positions
        image_width (int): Image width for normalization
        image_height (int): Image height for normalization
        
    Returns:
        dict: Heatmap data
    """
    if not positions:
        return {'heatmap_grid': [], 'max_density': 0}
    
    # Create grid
    grid_size = 20  # 20x20 grid
    heatmap = np.zeros((grid_size, grid_size))
    
    # Populate grid with position counts
    for x, y in positions:
        # Normalize positions to grid coordinates
        grid_x = int((x / image_width) * (grid_size - 1))
        grid_y = int((y / image_height) * (grid_size - 1))
        
        grid_x = max(0, min(grid_size - 1, grid_x))
        grid_y = max(0, min(grid_size - 1, grid_y))
        
        heatmap[grid_y, grid_x] += 1
    
    return {
        'heatmap_grid': heatmap.tolist(),
        'max_density': float(heatmap.max()),
        'grid_size': grid_size
    }

def main():
    """Main function to analyze player movement"""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting player movement analysis...")
    
    # Load detection data
    results_file = OUTPUTS_DIR / "inference_results" / "latest_results.json"
    
    try:
        if results_file.exists():
            with open(results_file, 'r') as f:
                results = json.load(f)
        else:
            logger.error(f"Results file not found: {results_file}")
            return False
        
        player_detections = results.get('player_detections', [])
        fps = results.get('fps', 30)
        
        if not player_detections:
            logger.error("No player detection data found")
            return False
        
        logger.info(f"Analyzing movement for {len(player_detections)} player detections")
        
        # Analyze movement patterns
        movement_analysis = analyze_movement_patterns(player_detections)
        
        # Add activity classifications
        for track_id, stats in movement_analysis.items():
            stats['activity_level'] = classify_player_activity(stats)
            
            # Generate heatmap data
            positions = stats['position_history']
            stats['heatmap'] = generate_player_heatmap_data(positions)
        
        # Generate summary statistics
        if movement_analysis:
            all_speeds = [stats['average_speed'] for stats in movement_analysis.values()]
            all_distances = [stats['total_distance_pixels'] for stats in movement_analysis.values()]
            
            summary = {
                'total_players_tracked': len(movement_analysis),
                'average_player_speed': float(np.mean(all_speeds)),
                'total_movement_distance': float(np.sum(all_distances)),
                'most_active_player': max(movement_analysis.keys(), 
                                        key=lambda k: movement_analysis[k]['average_speed']) if movement_analysis else None,
                'activity_distribution': {
                    level: sum(1 for stats in movement_analysis.values() 
                             if stats['activity_level'] == level)
                    for level in ['Very Active', 'Active', 'Moderate', 'Low Activity']
                }
            }
        else:
            summary = {'total_players_tracked': 0}
        
        # Save results
        output_file = OUTPUTS_DIR / "analysis_results" / "movement_analysis.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        final_results = {
            'player_movement': movement_analysis,
            'summary': summary,
            'analysis_parameters': {
                'fps': fps,
                'min_track_length': 10,
                'smoothing_window': 5
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        logger.info(f"Movement analysis completed: {output_file}")
        logger.info(f"Analyzed {len(movement_analysis)} player tracks")
        
        for track_id, stats in movement_analysis.items():
            logger.info(f"Player {track_id}: {stats['activity_level']}, "
                       f"Speed: {stats['average_speed']:.1f} px/s, "
                       f"Coverage: {stats['coverage']['unique_positions']} positions")
        
        return True
        
    except Exception as e:
        logger.error(f"Movement analysis failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)