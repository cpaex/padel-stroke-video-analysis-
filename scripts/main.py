#!/usr/bin/env python3
"""
Main orchestration script for padel stroke video analysis
Coordinates the entire analysis pipeline from video input to final results
"""

import sys
import cv2
import logging
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUTS_DIR, ensure_directories

def setup_logging():
    """Setup comprehensive logging"""
    ensure_directories()
    log_file = OUTPUTS_DIR / "logs" / f"main_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class PadelAnalysisPipeline:
    """
    Complete padel analysis pipeline
    """
    
    def __init__(self, video_path):
        """
        Initialize pipeline
        
        Args:
            video_path (Path): Input video path
        """
        self.logger = logging.getLogger(__name__)
        self.video_path = Path(video_path)
        self.results = {}
        
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
    
    def run_inference(self):
        """Run video inference and tracking"""
        self.logger.info("=== Step 1: Running Inference and Tracking ===")
        
        try:
            # Import and run batch inference
            from scripts.inference.batch_inference_and_tracking import VideoProcessor
            
            processor = VideoProcessor()
            results = processor.process_video(self.video_path, save_stubs=True)
            self.results.update(results)
            
            self.logger.info("Inference completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Inference failed: {e}")
            return False
    
    def run_analysis(self):
        """Run ball shot and player movement analysis"""
        self.logger.info("=== Step 2: Running Analysis ===")
        
        try:
            # Save intermediate results for analysis scripts
            temp_results_file = OUTPUTS_DIR / "inference_results" / "latest_results.json"
            temp_results_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(temp_results_file, 'w') as f:
                json.dump(self.results, f, indent=2, default=str)
            
            # Run ball shot analysis
            from scripts.analysis.analyze_ball_shots import main as analyze_shots
            if not analyze_shots():
                self.logger.warning("Ball shot analysis failed")
            
            # Run player movement analysis
            from scripts.analysis.analyze_player_movement import main as analyze_movement
            if not analyze_movement():
                self.logger.warning("Player movement analysis failed")
            
            # Load analysis results
            shot_file = OUTPUTS_DIR / "analysis_results" / "shot_analysis.json"
            movement_file = OUTPUTS_DIR / "analysis_results" / "movement_analysis.json"
            
            if shot_file.exists():
                with open(shot_file, 'r') as f:
                    self.results['shot_analysis'] = json.load(f)
            
            if movement_file.exists():
                with open(movement_file, 'r') as f:
                    movement_data = json.load(f)
                    self.results['movement_analysis'] = movement_data
            
            self.logger.info("Analysis completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {e}")
            return False
    
    def generate_visualization(self):
        """Generate output video with visualizations"""
        self.logger.info("=== Step 3: Generating Visualizations ===")
        
        try:
            # Create output video with annotations
            output_video = OUTPUTS_DIR / "processed_videos" / f"padel_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            output_video.parent.mkdir(parents=True, exist_ok=True)
            
            # Run mini-court display (this will create the annotated video)
            from scripts.analysis.display_mini_court_analytics import process_video_with_mini_court
            
            # Prepare analysis data
            analysis_data = {
                'player_detections': self.results.get('player_detections', []),
                'player_movement': self.results.get('movement_analysis', {}).get('player_movement', {}),
                'shot_analysis': self.results.get('shot_analysis', {})
            }
            
            process_video_with_mini_court(self.video_path, output_video, analysis_data)
            
            self.logger.info(f"Visualization completed: {output_video}")
            return True
            
        except Exception as e:
            self.logger.error(f"Visualization failed: {e}")
            return False
    
    def save_final_results(self):
        """Save comprehensive results"""
        self.logger.info("=== Step 4: Saving Final Results ===")
        
        try:
            # Create comprehensive results
            final_results = {
                'video_info': {
                    'input_video': str(self.video_path),
                    'processing_timestamp': datetime.now().isoformat(),
                    'fps': self.results.get('fps', 30),
                    'frame_count': self.results.get('frame_count', 0)
                },
                'detection_results': {
                    'players': self.results.get('player_detections', []),
                    'ball': self.results.get('ball_detections', []),
                    'court_keypoints': self.results.get('court_keypoints', None)
                },
                'analysis_results': {
                    'shot_analysis': self.results.get('shot_analysis', {}),
                    'movement_analysis': self.results.get('movement_analysis', {})
                },
                'summary_statistics': self.generate_summary_stats()
            }
            
            # Save comprehensive results
            results_file = OUTPUTS_DIR / "final_results" / f"padel_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            results_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(results_file, 'w') as f:
                json.dump(final_results, f, indent=2, default=str)
            
            self.logger.info(f"Final results saved: {results_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")
            return False
    
    def generate_summary_stats(self):
        """Generate summary statistics"""
        stats = {}
        
        # Player statistics
        movement_data = self.results.get('movement_analysis', {})
        if movement_data:
            player_movement = movement_data.get('player_movement', {})
            stats['total_players'] = len(player_movement)
            
            if player_movement:
                speeds = [p.get('average_speed', 0) for p in player_movement.values()]
                stats['average_player_speed'] = sum(speeds) / len(speeds)
                stats['max_player_speed'] = max(speeds)
        
        # Shot statistics
        shot_data = self.results.get('shot_analysis', {})
        if shot_data:
            hits = shot_data.get('hits', [])
            stats['total_shots'] = len(hits)
            
            patterns = shot_data.get('patterns', {})
            stats['shot_patterns'] = patterns
        
        # Detection statistics
        player_detections = self.results.get('player_detections', [])
        ball_detections = self.results.get('ball_detections', [])
        
        stats['detection_counts'] = {
            'player_detections': len(player_detections),
            'ball_detections': len(ball_detections)
        }
        
        return stats
    
    def run_complete_pipeline(self):
        """Run the complete analysis pipeline"""
        self.logger.info("=== Starting Complete Padel Analysis Pipeline ===")
        self.logger.info(f"Input video: {self.video_path}")
        
        try:
            # Step 1: Inference
            if not self.run_inference():
                self.logger.error("Pipeline failed at inference stage")
                return False
            
            # Step 2: Analysis
            if not self.run_analysis():
                self.logger.error("Pipeline failed at analysis stage")
                return False
            
            # Step 3: Visualization
            if not self.generate_visualization():
                self.logger.warning("Visualization failed, but continuing...")
            
            # Step 4: Save results
            if not self.save_final_results():
                self.logger.error("Failed to save final results")
                return False
            
            self.logger.info("=== Pipeline Completed Successfully ===")
            self.print_summary()
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {e}")
            return False
    
    def print_summary(self):
        """Print pipeline results summary"""
        self.logger.info("=== ANALYSIS SUMMARY ===")
        
        summary = self.generate_summary_stats()
        
        # Player summary
        self.logger.info(f"Players detected: {summary.get('total_players', 0)}")
        if 'average_player_speed' in summary:
            self.logger.info(f"Average player speed: {summary['average_player_speed']:.1f} px/s")
        
        # Shot summary
        self.logger.info(f"Shots detected: {summary.get('total_shots', 0)}")
        
        # Detection summary
        detection_counts = summary.get('detection_counts', {})
        self.logger.info(f"Total detections - Players: {detection_counts.get('player_detections', 0)}, Ball: {detection_counts.get('ball_detections', 0)}")
        
        # Output locations
        self.logger.info("=== OUTPUT LOCATIONS ===")
        self.logger.info(f"Processed videos: {OUTPUTS_DIR / 'processed_videos'}")
        self.logger.info(f"Analysis results: {OUTPUTS_DIR / 'analysis_results'}")
        self.logger.info(f"Final results: {OUTPUTS_DIR / 'final_results'}")

def main():
    """Main function"""
    # Setup logging
    logger = setup_logging()
    
    try:
        # Get video path from command line or use default
        if len(sys.argv) > 1:
            video_path = sys.argv[1]
        else:
            video_path = "sample_padel_video.mp4"  # Replace with actual default
            logger.warning(f"No video path provided, using default: {video_path}")
        
        # Create and run pipeline
        pipeline = PadelAnalysisPipeline(video_path)
        success = pipeline.run_complete_pipeline()
        
        if success:
            logger.info("Padel analysis completed successfully!")
        else:
            logger.error("Padel analysis failed!")
        
        return success
        
    except Exception as e:
        logger.error(f"Main pipeline failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)