
import sysconfig
import sys
import os
import time
import numpy as np
import pyarrow as pa
import pyzed.sl as sl
from dora import Node
from collections import deque
import cv2

numpy_path_in_mamba = sysconfig.get_paths()["purelib"]
sys.path.insert(0, numpy_path_in_mamba)

from robot_common.utils.astrabot_utils import track_frequency


class AstrabotZedNode:
    def __init__(self):
        # Environment Variables
        self.image_width = int(os.getenv("IMAGE_WIDTH", "640"))
        self.image_height = int(os.getenv("IMAGE_HEIGHT", "480"))
        self.fps = int(os.getenv("FPS", "30"))
        self.camera_id = os.getenv("SERIAL_NUMBER", None)
        
        # Features
        self.enable_depth = bool(int(os.getenv("ENABLE_DEPTH", "1")))
        self.enable_auto_exposure = bool(int(os.getenv("ENABLE_AUTO_EXPOSURE", "1")))
        self.color_exposure = int(os.getenv("COLOR_EXPOSURE", "100"))
        self.depth_exposure = int(os.getenv("DEPTH_EXPOSURE", "100"))
        
        # Visualization
        self.visualize = bool(int(os.getenv("VISUALIZE", "0")))
        self.visualize_depth = bool(int(os.getenv("VISUALIZE_DEPTH", "0")))
        self.depth_filter = bool(int(os.getenv("DEPTH_FILTER", "1")))
        
        # Resolution and depth mode
        self.zed_resolution_str = os.getenv("ZED_RESOLUTION", "HD720").upper()
        self.zed_depth_mode_str = os.getenv("ZED_DEPTH_MODE", "QUALITY").upper()
        
        # Internal objects
        self.zed = None
        self.node = None
        self.runtime_params = None
        self.left_mat = None
        self.right_mat = None
        self.depth_mat = None
        self.frame_times = deque(maxlen=30)
        self.last_frame_time = time.time()
        self._debug = bool(int(os.getenv("DEBUG", 0)))
        
        # Resolution and depth mode maps
        self.resolution_map = {
            "HD2K": sl.RESOLUTION.HD2K,
            "HD1080": sl.RESOLUTION.HD1080,
            "HD720": sl.RESOLUTION.HD720,
            "VGA": sl.RESOLUTION.VGA,
        }
        
        self.depth_mode_map = {
            "NONE": sl.DEPTH_MODE.NONE,
            "PERFORMANCE": sl.DEPTH_MODE.PERFORMANCE,
            "QUALITY": sl.DEPTH_MODE.QUALITY,
            "ULTRA": sl.DEPTH_MODE.ULTRA,
        }


    def setup_camera(self):
        """Initialize ZED camera with configuration"""
        try:
            self.zed = sl.Camera()
            
            # Get resolution and depth mode
            zed_resolution = self.resolution_map.get(self.zed_resolution_str, sl.RESOLUTION.HD720)
            zed_depth_mode = self.depth_mode_map.get(self.zed_depth_mode_str, sl.DEPTH_MODE.PERFORMANCE)
            
            # Initialize parameters
            init_params = sl.InitParameters(
                camera_resolution=zed_resolution,
                camera_fps=self.fps,
                depth_mode=zed_depth_mode,
                coordinate_units=sl.UNIT.METER,
                depth_minimum_distance=0.3,
                depth_maximum_distance=30.0,
            )
            
            # Set serial number if provided
            if self.camera_id is not None:
                try:
                    print(f"[astrabot_zed_node] Opening ZED camera with serial number: {self.camera_id}")
                    init_params.set_from_serial_number(int(self.camera_id))
                except ValueError:
                    print(f"[astrabot_zed_node] SERIAL_NUMBER={self.camera_id} is not an integer, ignoring...")
            
            # Open camera
            err = self.zed.open(init_params)
            if err != sl.ERROR_CODE.SUCCESS:
                print(f"[astrabot_zed_node] Failed to open ZED camera: {err}")
                return False

            # Configure exposure
            self._configure_exposure()

            # Initialize runtime parameters and mats
            self.runtime_params = sl.RuntimeParameters()
            self.left_mat = sl.Mat()
            self.right_mat = sl.Mat()
            self.depth_mat = sl.Mat()

            self._print_camera_info()

            return True

        except Exception as e:
            print(f"[astrabot_zed_node] Camera setup error: {e}")
            return False


    def _configure_exposure(self):
        """Configure camera exposure settings"""
        if self.enable_auto_exposure:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 1)
        else:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 0)
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, self.color_exposure)

        if not self.enable_auto_exposure and self.depth_exposure != self.color_exposure:
            print("[astrabot_zed_node] ZED uses the same exposure for color/depth. DEPTH_EXPOSURE is not applied.")


    def _print_camera_info(self):
        """Print camera information"""
        camera_info = self.zed.get_camera_information()
        print("================================================")
        print("[astrabot_zed_node] ZED Camera Info:")
        print(f"  Model:      {camera_info.camera_model}")
        print(f"  Serial:     {camera_info.serial_number}")
        print(f"  Resolution: {self.zed_resolution_str}")
        print(f"  FPS:        {self.fps}")
        print(f"  DepthMode:  {self.zed_depth_mode_str} (ENABLE_DEPTH={self.enable_depth})")
        print(f"  AutoExp:    {self.enable_auto_exposure}")
        if not self.enable_auto_exposure:
            print(f"  Exposure:   {self.color_exposure}")
        print(f"  Visualization: {self.visualize}")
        print("================================================")


    def process_frame(self):
        """Process a single frame from ZED camera"""
        if self.zed.grab(self.runtime_params) != sl.ERROR_CODE.SUCCESS:
            return None, None, None

        # Retrieve images
        self.zed.retrieve_image(self.left_mat, sl.VIEW.LEFT, sl.MEM.CPU)
        self.zed.retrieve_image(self.right_mat, sl.VIEW.RIGHT, sl.MEM.CPU)

        left_bgra = self.left_mat.get_data()
        right_bgra = self.right_mat.get_data()
        left_bgra = cv2.resize(left_bgra, (self.image_width, self.image_height))
        right_bgra = cv2.resize(right_bgra, (self.image_width, self.image_height))

        # Convert to RGB for output
        left_rgb = cv2.cvtColor(left_bgra, cv2.COLOR_BGRA2RGB)
        right_rgb = cv2.cvtColor(right_bgra, cv2.COLOR_BGRA2RGB)

        depth_data = None
        if self.enable_depth:
            depth_data = self._process_depth()

        return left_rgb, right_rgb, depth_data


    def _process_depth(self):
        """Process depth data"""
        self.zed.retrieve_measure(self.depth_mat, sl.MEASURE.DEPTH, sl.MEM.CPU)
        depth_data = self.depth_mat.get_data()
        depth_data = cv2.resize(depth_data, (self.image_width, self.image_height), interpolation=cv2.INTER_NEAREST)

        if self.depth_filter:
            depth_data = np.nan_to_num(depth_data, nan=-1, posinf=20.0, neginf=0.0)
            depth_data = np.clip(depth_data, 0.3, 20.0)

        if self.visualize_depth:
            depth_display = np.nan_to_num(depth_data, nan=0.0, posinf=0.0, neginf=0.0)
            max_val = np.maximum(depth_display.max(), 1)
            depth_display_8u = (depth_display / max_val * 255).astype(np.uint8)
            cv2.imshow("ZED Depth (Scaled)", depth_display_8u)

        return depth_data


    def setup(self):
        """Setup the ZED node"""
        if not self.setup_camera():
            print("[astrabot_zed_node] Camera initialization failed")
            return False

        self.node = Node()
        print("[astrabot_zed_node] Node initialized")
        return True


    def cleanup(self):
        """Cleanup resources"""
        if self.zed is not None:
            self.zed.close()
            print("[astrabot_zed_node] Camera released")

        if self.visualize or self.visualize_depth:
            cv2.destroyAllWindows()


    def run(self):
        """Main event loop"""
        try:
            for event in self.node:
                if event["id"] == "stop":
                    break

                left_rgb, right_rgb, depth_data = self.process_frame()
                if self._debug:
                    track_frequency(f"zed_camera_{self.camera_id}", print_interval=5.0)

                if left_rgb is not None and right_rgb is not None:
                    # Visualization
                    if self.visualize:
                        # cv2.imshow("ZED Left", left_rgb)
                        cv2.imshow("ZED Right", right_rgb)
                        cv2.waitKey(1)
                    
                    # Send outputs
                    left_meta = {"shape": left_rgb.shape}
                    right_meta = {"shape": right_rgb.shape}
                    
                    self.node.send_output("left_image", pa.array(left_rgb.ravel()), metadata=left_meta)
                    time.sleep(1e-4)
                    self.node.send_output("right_image", pa.array(right_rgb.ravel()), metadata=right_meta)
                    
                    # Send depth if enabled
                    if self.enable_depth and depth_data is not None:
                        depth_meta = {
                            "shape": depth_data.shape,
                            "dtype": "float32",
                            "units": "meters"
                        }
                        self.node.send_output("depth", pa.array(depth_data.ravel()), metadata=depth_meta)

        finally:
            self.cleanup()


def main():
    zed_node = AstrabotZedNode()
    if not zed_node.setup():
        return
    zed_node.run()


if __name__ == "__main__":
    main()