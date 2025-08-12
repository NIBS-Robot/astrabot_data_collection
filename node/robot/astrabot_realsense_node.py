


import os
import json
import numpy as np
import pyarrow as pa
from dora import Node
import pyrealsense2 as rs

from robot_common.utils.astrabot_utils import track_frequency




class AstrabotRealSenseNode:
    def __init__(self):
        self.image_width = int(os.getenv("IMAGE_WIDTH", "640"))
        self.image_height = int(os.getenv("IMAGE_HEIGHT", "480"))
        self.fps = int(os.getenv("FPS", 30))
        self.camera_id = str(os.getenv("SERIAL_NUMBER"))
        self.visualize = bool(int(os.getenv("VISUALIZE", 0)))
        self.enable_auto_exposure = int(os.getenv("ENABLE_AUTO_EXPOSURE", 1))
        self.color_exposure = int(os.getenv("COLOR_EXPOSURE", 400))
        self.enable_depth = int(os.getenv("ENABLE_DEPTH", 0))
        self.depth_exposure = int(os.getenv("DEPTH_EXPOSURE", 100))
        self.enable_stereo = int(os.getenv("ENABLE_STEREO", 0))
        self.visualize_depth = bool(int(os.getenv("VISUALIZE_DEPTH", "0")))
        self.depth_scale = float(os.getenv("DEPTH_SCALE", "0.001"))
        self.depth_filter = bool(int(os.getenv("DEPTH_FILTER", "1")))
        self.reset_camera = int(os.getenv("RESET_CAMERA", 1))
        self._debug = bool(int(os.getenv("DEBUG", 0)))

        self.pipe = None
        self.config = None
        self.profile = None
        self.color_sensor = None
        self.depth_sensor = None
        self.align = None
        self.intrinsics_dict = None
        self.model_name = None

        self.depth_filters = {
            "decimation": None,
            "spatial": None,
            "temporal": None,
            "hole_filling": None,
            "depth_to_disparity": None,
            "disparity_to_depth": None
        }

        if self.visualize or self.visualize_depth:
            import cv2
            cv2.setNumThreads(1)
            self.cv2 = cv2
        else:
            self.cv2 = None


    def setup(self):
        self.pipe = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(self.camera_id)
        self.config.enable_stream(rs.stream.color, self.image_width, self.image_height, rs.format.rgb8, self.fps)

        if self.enable_stereo:
            self.config.enable_stream(rs.stream.infrared, 1, self.image_width, self.image_height, rs.format.y8, self.fps)  # 左
            self.config.enable_stream(rs.stream.infrared, 2, self.image_width, self.image_height, rs.format.y8, self.fps)  # 右

        if self.enable_depth:
            self.config.enable_stream(rs.stream.depth, self.image_width, self.image_height, rs.format.z16, self.fps)

            if self.depth_filter:
                self.depth_filters["decimation"] = rs.decimation_filter()
                self.depth_filters["spatial"] = rs.spatial_filter()
                self.depth_filters["temporal"] = rs.temporal_filter()
                self.depth_filters["hole_filling"] = rs.hole_filling_filter()
                self.depth_filters["depth_to_disparity"] = rs.disparity_transform(True)
                self.depth_filters["disparity_to_depth"] = rs.disparity_transform(False)
        self.start_pipeline()


    def start_pipeline(self):
        self.profile = self.pipe.start(self.config)
        if self.enable_depth:
            self.depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = self.depth_sensor.get_depth_scale()
            print(f"[astrabot_realsense_node] depth scale: {self.depth_scale}")
            self.align = rs.align(rs.stream.color)

        for dev in rs.context().query_devices():
            if dev.get_info(rs.camera_info.serial_number) == self.camera_id:
                self.model_name = dev.get_info(rs.camera_info.name)
                break

        if self.model_name == "Intel RealSense D405":
            self.color_sensor = self.profile.get_device().first_depth_sensor()
        else:
            self.color_sensor = self.profile.get_device().first_color_sensor()
        
        self.configure_sensors()
        self.get_camera_intrinsics()


    def configure_sensors(self):
        if not self.enable_auto_exposure:
            self.color_sensor.set_option(rs.option.enable_auto_exposure, 0)
            if self.color_exposure:
                self.color_sensor.set_option(rs.option.exposure, self.color_exposure)
                print(f"[astrabot_realsense_node] color exposure set to {self.color_exposure}")
            
            if self.enable_depth and self.depth_sensor:
                self.depth_sensor.set_option(rs.option.enable_auto_exposure, 0)
                self.depth_sensor.set_option(rs.option.exposure, self.depth_exposure)
        else:
            self.color_sensor.set_option(rs.option.enable_auto_exposure, 1)
            if self.enable_depth and self.depth_sensor:
                self.depth_sensor.set_option(rs.option.enable_auto_exposure, 1)


    def get_camera_intrinsics(self):
        color_stream = self.profile.get_stream(rs.stream.color)
        color_profile = color_stream.as_video_stream_profile()

        actual_fps = color_profile.fps()
        actual_width = color_profile.width()
        actual_height = color_profile.height()

        print(f"[astrabot_realsense_node] camera ID: {self.camera_id}, fps: {actual_fps}, resolution: {actual_width} x {actual_height}")

        intrinsics = color_profile.get_intrinsics()
        self.intrinsics_dict = {
            "fx": float(intrinsics.fx),
            "fy": float(intrinsics.fy),
            "ppx": float(intrinsics.ppx),
            "ppy": float(intrinsics.ppy),
            "width": int(intrinsics.width),
            "height": int(intrinsics.height),
            "coeffs": [float(c) for c in intrinsics.coeffs]
        }


    def process_depth_frame(self, depth_frame):
        if self.depth_filter:
            filtered = self.depth_filters["depth_to_disparity"].process(depth_frame)
            filtered = self.depth_filters["spatial"].process(filtered)
            filtered = self.depth_filters["temporal"].process(filtered)
            filtered = self.depth_filters["disparity_to_depth"].process(filtered)
            filtered = self.depth_filters["hole_filling"].process(filtered)
            return filtered
        return depth_frame


    def process_frames(self, frames):
        if self.enable_depth:
            aligned_frames = self.align.process(frames)  
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if aligned_depth_frame:
                if self.depth_filter:
                    aligned_depth_frame = self.process_depth_frame(aligned_depth_frame)

                depth_image = np.asanyarray(aligned_depth_frame.get_data()) * self.depth_scale
                self.node.send_output("depth", pa.array(depth_image.ravel()), metadata={"shape": depth_image.shape})

                # if self.visualize_depth and self.cv2:
                #     depth_colormap = self.cv2.applyColorMap(
                #         self.cv2.convertScaleAbs(depth_image, alpha=255 / 2),
                #         self.cv2.COLORMAP_JET
                #     )
                #     self.cv2.imshow(f"{self.camera_id}_depth", depth_colormap)
        else:
            color_frame = frames.get_color_frame()

        color_images = np.asanyarray(color_frame.get_data())
        self.node.send_output("image", pa.array(color_images.ravel()), metadata={"shape": color_images.shape})
        # self.node.send_output("intrinsics", pa.array([json.dumps(self.intrinsics_dict)]))

        if self.enable_stereo:
            left_frame = frames.get_infrared_frame(1)
            right_frame = frames.get_infrared_frame(2)

            if left_frame and right_frame:
                left_image = np.asanyarray(left_frame.get_data())
                right_image = np.asanyarray(right_frame.get_data())

                # if self.visualize and self.cv2:
                #     preview = np.concatenate([left_image, right_image], axis=1)
                #     self.cv2.imshow('Stereo Preview', preview)

                self.node.send_output("left_image", pa.array(left_image.ravel()), metadata={"shape": left_image.shape})
                self.node.send_output("right_image", pa.array(right_image.ravel()), metadata={"shape": right_image.shape})

        if self.visualize and self.cv2:
            self.cv2.imshow(str(self.camera_id), color_images)
            if self.cv2.waitKey(1) & 0xFF == ord("q"):
                return False

        return True


    def cleanup(self):
        if (self.visualize or self.visualize_depth) and self.cv2:
            self.cv2.destroyAllWindows()
        
        if self.pipe:
            self.pipe.stop()
        
        print("================================================")
        print(f"[astrabot_realsense_node] realsense {self.camera_id} stopped")
        print("================================================")


    def run(self):
        try:
            self.node = Node()

            for event in self.node:
                if event["id"] == "stop":
                    break

                frames = self.pipe.wait_for_frames()

                if self._debug:
                    track_frequency(f"realsense_{self.camera_id}", print_interval=5.0)

                if not self.process_frames(frames):
                    break
        finally:
            self.cleanup()


def main():
    realsense_node = AstrabotRealSenseNode()
    realsense_node.setup()
    realsense_node.run()


if __name__ == "__main__":
    main()