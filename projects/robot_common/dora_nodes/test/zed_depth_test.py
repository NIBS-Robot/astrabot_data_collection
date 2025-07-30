"""
Author: Your Name
Description: Script to save ZED camera intrinsics, depth images, and visualize point cloud
"""
#import os
import sysconfig
import sys
import numpy as np
import pyzed.sl as sl
import time
import cv2
import open3d as o3d
numpy_path_in_mamba = sysconfig.get_paths()["purelib"]
sys.path.insert(0, numpy_path_in_mamba)


# Camera Configuration
SERIAL_NUMBER = 37527129
ZED_RESOLUTION = sl.RESOLUTION.HD720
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
    # Initialize ZED camera
    zed = sl.Camera()
    init_params = sl.InitParameters(
        camera_resolution=ZED_RESOLUTION,
        camera_fps=FPS,
        depth_mode=sl.DEPTH_MODE.QUALITY,
        coordinate_units=sl.UNIT.MILLIMETER,
        depth_minimum_distance=300.0,
        depth_maximum_distance=1000.0,
    )

    # Set serial number
    init_params.set_from_serial_number(SERIAL_NUMBER)

    # Open camera
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open ZED camera: {err}")

    # Get camera information with correct parameter access
    calibration_params = zed.get_camera_information().camera_configuration.calibration_parameters
    
    # Extract camera parameters
    left_cam = calibration_params.left_cam
    right_cam = calibration_params.right_cam
    stereo_transform = calibration_params.stereo_transform

    # Create Mats for images and depth
    left_mat = sl.Mat()
    right_mat = sl.Mat()
    depth_mat = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    # Capture a few frames to ensure stable measurements
    for _ in range(10):
        zed.grab(runtime_params)

    # Grab one more frame and save depth
    if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
        # Retrieve images
        zed.retrieve_image(left_mat, sl.VIEW.LEFT)
        zed.retrieve_image(right_mat, sl.VIEW.RIGHT)
        zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)

        # Get numpy arrays
        left_image = left_mat.get_data()
        right_image = right_mat.get_data()
        depth_data = depth_mat.get_data()
        
        # Resize images and depth to 640x480
        target_size = (1920, 1080)
        left_image = cv2.resize(left_image, target_size)
        right_image = cv2.resize(right_image, target_size)
        depth_data = cv2.resize(depth_data, target_size, interpolation=cv2.INTER_NEAREST)  # Use nearest neighbor for depth
        
        # Clean up depth data (replace inf/nan with sentinel values)
        depth_data = np.nan_to_num(depth_data, nan=-1, posinf=3000.0, neginf=0.0)
        
        # Create visualization of depth
        depth_display = depth_data.copy()
        depth_display = np.clip(depth_display, 0, 3000)  # Clip to reasonable range
        depth_display = (depth_display / 3000 * 255).astype(np.uint8)  # Normalize to 0-255

        # Create left camera intrinsic matrix
        left_intrinsic = np.array([
            [left_cam.fx, 0, left_cam.cx],
            [0, left_cam.fy, left_cam.cy],
            [0, 0, 1]
        ])

        # Create dictionary for camera parameters and images
        camera_params = {
            'left_intrinsics': left_intrinsic,
            'right_intrinsics': np.array([
                [right_cam.fx, 0, right_cam.cx],
                [0, right_cam.fy, right_cam.cy],
                [0, 0, 1]
            ]),
            'left_distortion': np.array(left_cam.disto),
            'right_distortion': np.array(right_cam.disto),
            'left_fov': {
                'horizontal': left_cam.h_fov,
                'vertical': left_cam.v_fov
            },
            'right_fov': {
                'horizontal': right_cam.h_fov,
                'vertical': right_cam.v_fov
            },
            'stereo_transform': {
                'orientation': np.array(stereo_transform.get_orientation().get()),
                'translation': np.array(stereo_transform.get_translation().get())
            },
            'resolution': {
                'width': zed.get_camera_information().camera_configuration.resolution.width,
                'height': zed.get_camera_information().camera_configuration.resolution.height
            },
            'left_image': left_image,
            'right_image': right_image,
            'depth': depth_data
        }

        # Save everything to npz file
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"zed_calibration_{timestamp}.npz"
        np.savez(filename, **camera_params)
        print(f"Saved camera parameters and images to {filename}")

        # Display images
        # cv2.imshow("Left Image", left_image)
        # cv2.imshow("Right Image", right_image)
        # cv2.imshow("Depth Map", depth_colormap)
        # print("\nPress any key to continue to point cloud visualization...")
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        # Create and visualize point cloud
        print("\nCreating point cloud...")
        pcd = create_point_cloud(depth_data, cv2.cvtColor(left_image, cv2.COLOR_BGR2RGB), left_intrinsic)
        
        # Add coordinate frame
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)  # 100mm size
        
        # Visualize point cloud
        print("Displaying point cloud... Close the window to exit.")
        o3d.visualization.draw_geometries([pcd, coordinate_frame])

        # Print some key parameters for verification
        print("\nKey Camera Parameters:")
        print(f"Left Camera Focal Length (fx): {left_cam.fx}")
        print(f"Left Camera First Distortion Coefficient (k1): {left_cam.disto[0]}")
        print(f"Stereo Translation X: {stereo_transform.get_translation().get()[0]}")
        print(f"Left Camera Horizontal FOV: {left_cam.h_fov} degrees")
        print(f"Depth shape: {depth_data.shape}")
        print(f"Depth range: {np.min(depth_data):.2f}mm to {np.max(depth_data):.2f}mm")

    # Clean up
    zed.close()
    print("\nCamera closed successfully")

if __name__ == "__main__":
    main()