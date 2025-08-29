#!/usr/bin/env python3
"""
Video to Image Frame Converter

This script finds all MP4 files in a directory and converts them to PNG image frames
with a configurable sample rate (frames per second).

python vit_mae/convert_video_to_image.py data/videos /tmp/test_output --preview
"""

import os
import cv2
import argparse
from pathlib import Path
from tqdm import tqdm
import glob


def get_video_info(video_path):
    """Get basic information about a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    return {
        'fps': fps,
        'frame_count': frame_count,
        'duration': duration
    }


def extract_frames(video_path, output_dir, sample_rate=10, max_frames=None):
    """
    Extract frames from a video at a specified sample rate.
    
    Args:
        video_path: Path to the input video file
        output_dir: Directory to save extracted frames
        sample_rate: Frames per second to extract (default: 10 Hz)
        max_frames: Maximum number of frames to extract (None for all)
    
    Returns:
        Number of frames extracted
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return 0
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if original_fps <= 0:
        print(f"Error: Invalid FPS for video {video_path}")
        cap.release()
        return 0
    
    # Calculate frame interval based on sample rate
    frame_interval = max(1, int(original_fps / sample_rate))
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    frame_count = 0
    extracted_count = 0
    
    print(f"Processing {video_path.name}:")
    print(f"  Original FPS: {original_fps:.2f}")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Frame interval: {frame_interval}")
    print(f"  Total frames: {total_frames}")
    
    # Progress bar for this video
    pbar = tqdm(total=total_frames, desc="Extracting frames", unit="frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Extract frame at specified intervals
        if frame_count % frame_interval == 0:
            if max_frames and extracted_count >= max_frames:
                break
                
            # Generate output filename
            frame_filename = f"frame_{extracted_count:06d}.png"
            frame_path = output_dir / frame_filename
            
            # Save frame as PNG
            cv2.imwrite(str(frame_path), frame)
            extracted_count += 1
        
        frame_count += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    print(f"  Extracted {extracted_count} frames to {output_dir}")
    return extracted_count


def process_videos(input_dir, output_base_dir, sample_rate=10, max_frames=None):
    """
    Process all MP4 files in the input directory and subdirectories.
    
    Args:
        input_dir: Directory containing MP4 files
        output_base_dir: Base directory for output images
        sample_rate: Frames per second to extract
        max_frames: Maximum frames per video (None for all)
    """
    input_path = Path(input_dir)
    output_path = Path(output_base_dir)
    
    # Find all MP4 files recursively
    video_files = list(input_path.rglob("*.mp4"))
    
    if not video_files:
        print(f"No MP4 files found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} MP4 files to process")
    
    total_extracted = 0
    failed_videos = []
    
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}] Processing: {video_path}")
        
        # Get video info
        video_info = get_video_info(video_path)
        if video_info is None:
            print(f"  Skipping {video_path} (could not read video info)")
            failed_videos.append(video_path)
            continue
        
        # Create output directory maintaining the folder structure
        relative_path = video_path.relative_to(input_path)
        video_name = video_path.stem  # filename without extension
        
        # Create output path: output_base/chunk-000/observation_images_chest/episode_000000/
        output_dir = output_path / relative_path.parent / video_name
        
        # Extract frames
        try:
            extracted = extract_frames(video_path, output_dir, sample_rate, max_frames)
            total_extracted += extracted
        except Exception as e:
            print(f"  Error processing {video_path}: {e}")
            failed_videos.append(video_path)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total videos processed: {len(video_files) - len(failed_videos)}/{len(video_files)}")
    print(f"Total frames extracted: {total_extracted}")
    print(f"Output directory: {output_path}")
    
    if failed_videos:
        print(f"\nFailed videos ({len(failed_videos)}):")
        for video in failed_videos:
            print(f"  - {video}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert MP4 videos to PNG image frames",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract frames at 10 Hz from all videos
  python convert_video_to_image.py /path/to/videos /path/to/output --sample-rate 10
  
  # Extract frames at 5 Hz with maximum 100 frames per video
  python convert_video_to_image.py /path/to/videos /path/to/output --sample-rate 5 --max-frames 100
        """
    )
    
    parser.add_argument(
        "input_dir",
        help="Directory containing MP4 files (will search recursively)"
    )
    
    parser.add_argument(
        "output_dir", 
        help="Output directory for extracted frames"
    )
    
    parser.add_argument(
        "--sample-rate", "-r",
        type=float,
        default=10.0,
        help="Sample rate in Hz (frames per second to extract, default: 10)"
    )
    
    parser.add_argument(
        "--max-frames", "-m",
        type=int,
        default=None,
        help="Maximum number of frames to extract per video (default: all frames)"
    )
    
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview mode: show video info without extracting frames"
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return 1
    
    if args.preview:
        # Preview mode: just show video information
        input_path = Path(args.input_dir)
        video_files = list(input_path.rglob("*.mp4"))
        
        print(f"Found {len(video_files)} MP4 files:")
        for video_path in video_files[:10]:  # Show first 10
            info = get_video_info(video_path)
            if info:
                print(f"  {video_path.name}: {info['duration']:.1f}s, {info['fps']:.1f} FPS, {info['frame_count']} frames")
        
        if len(video_files) > 10:
            print(f"  ... and {len(video_files) - 10} more videos")
        
        estimated_frames = 0
        for video_path in video_files:
            info = get_video_info(video_path)
            if info and info['fps'] > 0:
                estimated_frames += int(info['duration'] * args.sample_rate)
        
        print(f"\nEstimated total frames at {args.sample_rate} Hz: {estimated_frames:,}")
        return 0
    
    # Process videos
    process_videos(args.input_dir, args.output_dir, args.sample_rate, args.max_frames)
    return 0


if __name__ == "__main__":
    exit(main())
