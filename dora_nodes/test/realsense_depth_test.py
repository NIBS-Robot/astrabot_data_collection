#!/usr/bin/env python3

import numpy as np
import pyrealsense2 as rs
import time
import cv2
import sys
import sysconfig
import open3d as o3d

# Camera Configuration
SERIAL_NUMBER = "218622274762"  # Your D455 camera serial number
RESOLUTION = (1280, 720)  # HD resolution
TARGET_RESOLUTION = (1280, 720)  # Target resolution for processing
FPS = 30

def create_point_cloud(depth, color, intrinsic):
    """Create point cloud from depth and color images."""
    # Create Open3D image objects
    depth_o3d = o3d.geometry.Image(depth.astype(np.float32))
    color_o3d = o3d.geometry.Image(color.astype(np.uint8))

    # Create RGBD image
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, 
        depth_o3d,
        depth_scale=1.0,  # depth is already in mm
        depth_trunc=3000.0,  # max depth in mm
        convert_rgb_to_intensity=False
    )

    # Create Open3D intrinsic matrix
    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width=depth.shape[1],
        height=depth.shape[0],
        fx=intrinsic[0, 0], 
        fy=intrinsic[1, 1], 
        cx=intrinsic[0, 2], 
        cy=intrinsic[1, 2]
    )

    # Create point cloud
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, intrinsic_o3d
    )

    return pcd

def main():
    # Initialize RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    # Configure streams
    if SERIAL_NUMBER:
        config.enable_device(str(SERIAL_NUMBER))
    
    config.enable_stream(rs.stream.depth, RESOLUTION[0], RESOLUTION[1], rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, RESOLUTION[0], RESOLUTION[1], rs.format.bgr8, FPS)

    # Start streaming
    profile = pipeline.start(config)

    # Get depth sensor and scale
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"Depth Scale is: {depth_scale}")

    # Get camera intrinsics
    depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
    depth_intrinsics = depth_profile.get_intrinsics()
    
    # Create intrinsic matrix
    intrinsic_matrix = np.array([
        [depth_intrinsics.fx, 0, depth_intrinsics.ppx],
        [0, depth_intrinsics.fy, depth_intrinsics.ppy],
        [0, 0, 1]
    ])

    # Calculate scale factors for resizing
    scale_x = TARGET_RESOLUTION[0] / RESOLUTION[0]
    scale_y = TARGET_RESOLUTION[1] / RESOLUTION[1]

    # Adjust intrinsic matrix for resized images
    intrinsic_matrix[0, 0] *= scale_x  # fx
    intrinsic_matrix[1, 1] *= scale_y  # fy
    intrinsic_matrix[0, 2] *= scale_x  # cx
    intrinsic_matrix[1, 2] *= scale_y  # cy

    try:
        # Skip first few frames to allow auto-exposure to stabilize
        for _ in range(30):
            pipeline.wait_for_frames()

        print("\nPress 'q' to quit, 's' to save current frame and show point cloud")

        while True:
            # Get frames
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue

            # Convert to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Resize images to target resolution
            depth_image = cv2.resize(depth_image, TARGET_RESOLUTION, interpolation=cv2.INTER_NEAREST)  # Use nearest neighbor for depth
            color_image = cv2.resize(color_image, TARGET_RESOLUTION)
            
            # Convert depth to millimeters
            depth_image = depth_image * depth_scale * 1000  # Convert to millimeters

            # Create visualization of depth
            depth_display = depth_image.copy()
            depth_display = np.clip(depth_display, 0, 3000)  # Clip to reasonable range
            depth_display = (depth_display / 3000 * 255).astype(np.uint8)  # Normalize to 0-255
            depth_colormap = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)
            
            # Display depth image
            cv2.imshow("Depth Map", depth_colormap)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"depth_frame_{timestamp}.npz"
                np.savez(filename, depth=depth_image, intrinsics=intrinsic_matrix)
                print(f"Saved depth frame to {filename}")

                # Create and visualize point cloud
                print("\nCreating point cloud...")
                pcd = create_point_cloud(depth_image, cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB), intrinsic_matrix)
                
                # Add coordinate frame
                coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)  # 100mm size
                
                # Visualize point cloud
                print("Displaying point cloud... Close the window to exit.")
                o3d.visualization.draw_geometries([pcd, coordinate_frame])

        # Print some key parameters for verification
        print("\nKey Camera Parameters:")
        print(f"Focal Length (fx): {depth_intrinsics.fx}")
        print(f"Principal Point (cx, cy): ({depth_intrinsics.ppx}, {depth_intrinsics.ppy})")
        print(f"Depth shape: {depth_image.shape}")
        print(f"Depth range: {np.min(depth_image):.2f}mm to {np.max(depth_image):.2f}mm")

    finally:
        # Clean up
        pipeline.stop()
        cv2.destroyAllWindows()
        print("\nCamera closed successfully")

if __name__ == "__main__":
    main() 