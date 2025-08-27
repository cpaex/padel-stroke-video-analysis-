#!/usr/bin/env python3
"""
Conversion utilities for padel analysis
Handles coordinate transformations and unit conversions
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import COURT_DIMENSIONS, PLAYER_CONFIG

def convert_pixels_to_meters(pixel_distance, reference_height_pixels, reference_height_meters=None):
    """
    Convert pixel distance to meters using reference object
    
    Args:
        pixel_distance (float): Distance in pixels
        reference_height_pixels (float): Reference object height in pixels
        reference_height_meters (float): Reference object height in meters
        
    Returns:
        float: Distance in meters
    """
    if reference_height_meters is None:
        reference_height_meters = PLAYER_CONFIG["average_player_height_meters"]
    
    if reference_height_pixels <= 0:
        return 0.0
    
    pixels_per_meter = reference_height_pixels / reference_height_meters
    return pixel_distance / pixels_per_meter

def convert_meters_to_pixels(meter_distance, reference_height_pixels, reference_height_meters=None):
    """
    Convert meter distance to pixels using reference object
    
    Args:
        meter_distance (float): Distance in meters
        reference_height_pixels (float): Reference object height in pixels
        reference_height_meters (float): Reference object height in meters
        
    Returns:
        float: Distance in pixels
    """
    if reference_height_meters is None:
        reference_height_meters = PLAYER_CONFIG["average_player_height_meters"]
    
    if reference_height_meters <= 0:
        return 0.0
    
    pixels_per_meter = reference_height_pixels / reference_height_meters
    return meter_distance * pixels_per_meter

def normalize_coordinates(point, image_width, image_height):
    """
    Normalize coordinates to [0, 1] range
    
    Args:
        point (tuple): (x, y) coordinates
        image_width (int): Image width
        image_height (int): Image height
        
    Returns:
        tuple: Normalized coordinates
    """
    x, y = point
    return (x / image_width, y / image_height)

def denormalize_coordinates(normalized_point, image_width, image_height):
    """
    Denormalize coordinates from [0, 1] to pixel coordinates
    
    Args:
        normalized_point (tuple): Normalized (x, y) coordinates
        image_width (int): Target image width
        image_height (int): Target image height
        
    Returns:
        tuple: Pixel coordinates
    """
    x_norm, y_norm = normalized_point
    return (int(x_norm * image_width), int(y_norm * image_height))

def transform_court_coordinates(image_points, court_keypoints, target_court_size=None):
    """
    Transform image coordinates to standardized court coordinates
    
    Args:
        image_points (list): Points in image coordinates
        court_keypoints (np.ndarray): Court reference keypoints
        target_court_size (tuple): Target court size in meters
        
    Returns:
        list: Transformed court coordinates
    """
    if target_court_size is None:
        target_court_size = (COURT_DIMENSIONS["width"], COURT_DIMENSIONS["length"])
    
    # This is a simplified transformation
    # In practice, you would use perspective transformation or homography
    
    if court_keypoints is None or len(court_keypoints) < 4:
        # Fallback to proportional scaling
        court_width, court_length = target_court_size
        
        # Assume image bounds represent court bounds
        transformed_points = []
        for point in image_points:
            x_court = (point[0] / 1280) * court_width  # Assuming 1280px width
            y_court = (point[1] / 720) * court_length   # Assuming 720px height
            transformed_points.append([x_court, y_court])
        
        return transformed_points
    
    # TODO: Implement proper perspective transformation using court_keypoints
    # This would involve calculating homography matrix and applying transformation
    
    return image_points

def calculate_speed_kmh(distance_meters, time_seconds):
    """
    Calculate speed in km/h from distance and time
    
    Args:
        distance_meters (float): Distance in meters
        time_seconds (float): Time in seconds
        
    Returns:
        float: Speed in km/h
    """
    if time_seconds <= 0:
        return 0.0
    
    speed_ms = distance_meters / time_seconds
    speed_kmh = speed_ms * 3.6  # Convert m/s to km/h
    return speed_kmh

def calculate_trajectory_angle(start_point, end_point):
    """
    Calculate trajectory angle in degrees
    
    Args:
        start_point (tuple): Starting point (x, y)
        end_point (tuple): Ending point (x, y)
        
    Returns:
        float: Angle in degrees
    """
    dx = end_point[0] - start_point[0]
    dy = end_point[1] - start_point[1]
    
    angle_rad = np.arctan2(dy, dx)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg