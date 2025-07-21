"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-30 14:39:49
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-30 14:52:37
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/add_mask.py
Description: Enhanced mask node that works with local annotation interface
"""

import numpy as np
from dora import Node
import json
import pyarrow as pa
import cv2
import os


def create_mask_around_point(mask, x, y, pixel_size=15):
    """Create a pixel_size x pixel_size mask around point (x, y) for 3-channel grayscale mask"""
    height, width = mask.shape[:2]
    half_size = pixel_size // 2

    # Calculate bounds with boundary checking
    y_min = max(0, y - half_size)
    y_max = min(height, y + half_size + 1)
    x_min = max(0, x - half_size)
    x_max = min(width, x + half_size + 1)

    # Set the region to white (255, 255, 255) for grayscale mask in 3 channels
    mask[y_min:y_max, x_min:x_max, :] = 255  # All channels set to 255 (white)

    return mask


def main():
    node = Node()
    all_points = []
    image_height, image_width = 480, 640
    pixel_size = int(
        os.getenv("PIXEL_SIZE", 15)
    )  # Configurable mask size parameter from env

    print(f"[AddMask] Node started. Mask size: {pixel_size}x{pixel_size} pixels")

    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "image":
                image = event["value"]
                image = image.to_numpy()

                # Update image dimensions from actual image
                shape = event["metadata"]["shape"]
                image = image.reshape(shape)
                image_height, image_width = shape[0], shape[1]

                # Always create a fresh mask (3 channels for mask output)
                mask = np.zeros((image_height, image_width, 3), dtype=np.uint8)

                # Add points to mask only if all_points is not empty
                if all_points:
                    for point in all_points:
                        if len(point) == 3:  # [action_type, x, y]
                            action_type, px, py = point
                        elif len(point) == 2:  # [x, y]
                            px, py = point
                            action_type = None
                        else:
                            continue  # Skip invalid points
                        mask = create_mask_around_point(
                            mask, px, py, pixel_size=pixel_size
                        )

                # Create visualization: overlay red mask on original image
                vis_image = image.copy()

                # Create mask overlay for visualization with boxes
                if all_points:  # Only if there are points
                    for point in all_points:
                        if len(point) == 3:  # [action_type, x, y]
                            action_type, px, py = point
                        elif len(point) == 2:  # [x, y]
                            px, py = point
                            action_type = None
                        else:
                            continue  # Skip invalid points
                            
                        if action_type is not None:
                            box_size = 30
                            half_size = box_size // 2
                            x1, y1 = px - half_size, py - half_size
                            x2, y2 = px + half_size, py + half_size
                            
                            if action_type == "pick":
                                # Green box for pick action
                                cv2.circle(vis_image, (px, py), 4, (0, 255, 0), -1)
                                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                            elif action_type == "place":
                                # Red box for place action
                                cv2.circle(vis_image, (px, py), 4, (255, 0, 0), -1)
                                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (255, 0, 0), 3)

                # Send the mask as output (3 channels)
                node.send_output(
                    "mask", pa.array(mask.ravel()), metadata={"shape": shape}
                )
                node.send_output(
                    "image_vis", pa.array(vis_image.ravel()), metadata={"shape": shape}
                )

            elif event["id"] == "uv_data":
                if event["value"]:
                    # Get coordinate data string
                    coord_data_str = event["value"][0].as_py()

                    try:
                        # Parse JSON and get coordinates
                        coord_data = json.loads(coord_data_str)

                        # Get pixel coordinates directly (no need to multiply by image dimensions)
                        x = int(coord_data["intersectionPoint"]["x"])
                        y = int(coord_data["intersectionPoint"]["y"])
                        action_type = coord_data.get("action_type")

                        # Validate coordinates
                        if 0 <= x < image_width and 0 <= y < image_height:
                            if action_type is not None:
                                point = [action_type, x, y]
                            else:
                                point = [x, y]

                            all_points.append(point)
                            print(
                                f"[AddMask] Added pixel point {len(all_points)}: ({x}, {y})"
                            )
                        else:
                            print(f"[AddMask] Invalid pixel coordinates: ({x}, {y})")

                    except (json.JSONDecodeError, KeyError, ValueError) as e:
                        print(f"[AddMask] Error parsing coordinate data: {e}")

            elif event["id"] == "text_input":
                if event["value"]:
                    # Get text input
                    text_input = event["value"][0].as_py()
                    print(f"[AddMask] Text input: {text_input}")

                    # Check for special commands
                    text_lower = text_input.strip().lower()
                    if text_lower == "clear":
                        all_points = []
                        print("[AddMask] Cleared all points")
                        continue
                    elif text_lower == "undo" and all_points:
                        removed_point = all_points.pop()
                        print(f"[AddMask] Removed last point: {removed_point}")
                        continue

                    # Parse space-separated coordinates (e.g., "0.5 0.1")
                    try:
                        coords = text_input.strip().split()
                        if len(coords) == 2:
                            # Parse normalized coordinates (0-1)
                            x_norm = float(coords[0])
                            y_norm = float(coords[1])

                            # Convert to image coordinates
                            x = int(x_norm * image_width)
                            y = int(y_norm * image_height)

                            # Validate coordinates
                            if 0 <= x < image_width and 0 <= y < image_height:
                                point = [x, y]

                                # Only append if point is not already in the list
                                if point not in all_points:
                                    all_points.append(point)
                                    print(
                                        f"[AddMask] Added text point {len(all_points)}: ({x}, {y}) from normalized ({x_norm}, {y_norm})"
                                    )
                                else:
                                    print(
                                        f"[AddMask] Text point ({x}, {y}) already exists"
                                    )
                            else:
                                print(f"[AddMask] Invalid text coordinates: ({x}, {y})")
                        else:
                            print(
                                f"[AddMask] Invalid text format: '{text_input}' (expected: 'x y' or 'clear' or 'undo')"
                            )
                    except (ValueError, IndexError) as e:
                        print(
                            f"[AddMask] Error parsing coordinates from '{text_input}': {e}"
                        )

            elif event["id"] == "reset":
                all_points = []
                print("[AddMask] Reset: cleared all points")

            elif event["id"] == "reset_image":
                all_points = []
                print("[AddMask] Reset: cleared all points")

            elif event["id"] == "delete_point":
                pressed = event["value"][0].as_py()
                print(f"[AddMask] Delete point: {pressed}")
                if pressed:
                    if all_points:
                        removed_point = all_points.pop()
                        print(
                            f"[AddMask] Deleted last point: {removed_point} (remaining: {len(all_points)})"
                        )
                    else:
                        print("[AddMask] No points to delete")

            elif event["id"] == "stop":
                break

    print("[AddMask] Node stopped")


if __name__ == "__main__":
    main()
