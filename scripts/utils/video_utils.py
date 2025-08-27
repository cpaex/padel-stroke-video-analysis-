#!/usr/bin/env python3
"""
Video utility functions for padel analysis
Handles video reading, writing, and processing operations
"""

import cv2
import numpy as np
from pathlib import Path
import logging

def read_video(video_path):
    """
    Read video frames from file
    
    Args:
        video_path (Path or str): Path to video file
        
    Returns:
        tuple: (frames, fps, frame_info)
    """
    logger = logging.getLogger(__name__)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_idx += 1
        
        if frame_idx % 100 == 0:
            logger.info(f"Reading frames: {frame_idx}/{total_frames}")
    
    cap.release()
    
    frame_info = {
        'fps': fps,
        'width': width,
        'height': height,
        'total_frames': len(frames)
    }
    
    logger.info(f"Video loaded: {len(frames)} frames at {fps} FPS")
    return frames, fps, frame_info

def save_video(frames, output_path, fps=30, codec='mp4v'):
    """
    Save frames to video file
    
    Args:
        frames (list): List of frame arrays
        output_path (Path or str): Output video path
        fps (float): Frame rate
        codec (str): Video codec
    """
    logger = logging.getLogger(__name__)
    
    if not frames:
        raise ValueError("No frames to save")
    
    # Get frame dimensions
    height, width = frames[0].shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    for i, frame in enumerate(frames):
        out.write(frame)
        
        if i % 100 == 0:
            logger.info(f"Writing frames: {i}/{len(frames)}")
    
    out.release()
    logger.info(f"Video saved: {output_path}")

def resize_frame(frame, target_size=None, scale_factor=None):
    """
    Resize frame to target size or scale factor
    
    Args:
        frame (np.ndarray): Input frame
        target_size (tuple): Target (width, height)
        scale_factor (float): Scale factor
        
    Returns:
        np.ndarray: Resized frame
    """
    if target_size:
        return cv2.resize(frame, target_size)
    elif scale_factor:
        width = int(frame.shape[1] * scale_factor)
        height = int(frame.shape[0] * scale_factor)
        return cv2.resize(frame, (width, height))
    else:
        return frame

def extract_frames_at_intervals(video_path, interval_seconds=1, max_frames=None):
    """
    Extract frames at regular intervals
    
    Args:
        video_path (Path): Video file path
        interval_seconds (float): Interval between frames
        max_frames (int): Maximum frames to extract
        
    Returns:
        list: Extracted frames
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval_frames = int(fps * interval_seconds)
    
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % interval_frames == 0:
            frames.append(frame)
            
            if max_frames and len(frames) >= max_frames:
                break
        
        frame_idx += 1
    
    cap.release()
    return frames