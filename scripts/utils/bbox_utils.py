#!/usr/bin/env python3
"""
Bounding box utility functions for padel analysis
"""

import numpy as np
from scipy.spatial.distance import euclidean

def get_center_of_bbox(bbox):
    """Get center point of bounding box"""
    x1, y1, x2, y2 = bbox
    return [(x1 + x2) / 2, (y1 + y2) / 2]

def get_foot_position(bbox):
    """Get foot position (bottom center) of bounding box"""
    x1, y1, x2, y2 = bbox
    return [(x1 + x2) / 2, y2]

def measure_distance(point1, point2):
    """Measure euclidean distance between two points"""
    return euclidean(point1, point2)

def get_closest_keypoint_index(point, keypoints):
    """Find closest keypoint to given point"""
    distances = [measure_distance(point, kp[:2]) for kp in keypoints]
    return distances.index(min(distances))

def measure_xy_distance(point1, point2):
    """Measure distance in x and y separately"""
    return abs(point1[0] - point2[0]), abs(point1[1] - point2[1])

def get_height_of_bbox(bbox):
    """Get height of bounding box"""
    return bbox[3] - bbox[1]

def get_width_of_bbox(bbox):
    """Get width of bounding box"""
    return bbox[2] - bbox[0]

def calculate_bbox_area(bbox):
    """Calculate area of bounding box"""
    width = get_width_of_bbox(bbox)
    height = get_height_of_bbox(bbox)
    return width * height

def bbox_iou(bbox1, bbox2):
    """Calculate Intersection over Union of two bounding boxes"""
    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2
    
    # Calculate intersection area
    ix1 = max(x1, x3)
    iy1 = max(y1, y3)
    ix2 = min(x2, x4)
    iy2 = min(y2, y4)
    
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    
    intersection = (ix2 - ix1) * (iy2 - iy1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x4 - x3) * (y4 - y3)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0