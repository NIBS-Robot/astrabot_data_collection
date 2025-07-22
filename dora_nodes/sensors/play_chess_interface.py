"""
Local Annotation Interface
Author: Jihai Zhao
Date: 2025-01-27
Description: Local web-based interface for image annotation with mouse click interaction.
"""

import numpy as np
import cv2
from dora import Node
import pyarrow as pa
import base64
import json
import threading
import time
from flask import Flask, render_template_string, request, jsonify
import queue
from robot_planning.chess.gemini_planner import GeminiChessPlanner
from robot_planning.chess.vlm_planner import ChessPlanner
import os


class LocalAnnotationInterface:
    def __init__(self):
        self.node = Node()
        self.current_image = None
        self.image_queue = queue.Queue(maxsize=1)  # Only need to store 1 image now
        self.coordinate_queue = queue.Queue()

        # Flask app setup
        self.app = Flask(__name__)
        self.app.config["SECRET_KEY"] = "annotation_interface_key"

        # Image dimensions
        self.image_width = 640
        self.image_height = 480

        # Server settings
        self.host = "127.0.0.1"
        self.port = 5000

        self.setup_routes()

        self.planner = GeminiChessPlanner(chess_color=str(os.getenv("CHESS_COLOR")))
        # self.planner = ChessPlanner(player_side=str(os.getenv("CHESS_COLOR")))

        print(f"[LocalAnnotationInterface] Starting on http://{self.host}:{self.port}")

    def setup_routes(self):
        @self.app.route("/")
        def index():
            return render_template_string(HTML_TEMPLATE)

        @self.app.route("/get_image")
        def get_image():
            if not self.image_queue.empty():
                image_data = self.image_queue.get_nowait()
                return jsonify(
                    {
                        "image": image_data,
                        "width": self.image_width,
                        "height": self.image_height,
                    }
                )
            else:
                return jsonify({"image": None})

        @self.app.route("/click", methods=["POST"])
        def handle_click():
            try:
                data = request.get_json()
                x = float(data["x"])
                y = float(data["y"])

                # Validate pixel coordinates
                x = max(0, min(x, self.image_width - 1))
                y = max(0, min(y, self.image_height - 1))

                # Create coordinate data with pixel coordinates (not normalized)
                coord_data = {"intersectionPoint": {"x": int(x), "y": int(y)}}

                self.coordinate_queue.put(json.dumps(coord_data))

                return jsonify(
                    {"status": "success", "pixel_x": int(x), "pixel_y": int(y)}
                )

            except Exception as e:
                print(f"[LocalAnnotationInterface] Error handling click: {e}")
                return jsonify({"status": "error", "message": str(e)})

        @self.app.route("/pick", methods=["POST"])
        def handle_pick():
            try:
                if self.current_image is None:
                    return jsonify({"status": "error", "message": "No image available"})
                crop_box_pick = (
                    310,
                    280,
                    470,
                    370,
                )
                image = self.current_image
                result = self.planner.plan_pick_chess(image, crop_box=crop_box_pick)

                # Parse planner result to get coordinates for uv_data
                try:
                    parsed_result = self.planner._parse_json(result)
                    bounding_boxes = json.loads(parsed_result)

                    if bounding_boxes:
                        bbox = bounding_boxes[0]
                        box_coords = bbox.get("box_2d", [0, 0, 0, 0])

                        # Convert normalized coordinates to pixel coordinates
                        height, width = self.image_height, self.image_width
                        abs_y1 = int(box_coords[0] / 1000 * height)
                        abs_x1 = int(box_coords[1] / 1000 * width)
                        abs_y2 = int(box_coords[2] / 1000 * height)
                        abs_x2 = int(box_coords[3] / 1000 * width)

                        # Calculate center point
                        center_x = int((abs_x1 + abs_x2) / 2)
                        center_y = int((abs_y1 + abs_y2) / 2)

                        # Create uv_data format with action type
                        coord_data = {
                            "action_type": "pick",
                            "intersectionPoint": {"x": center_x, "y": center_y},
                            "label": bbox.get("label", "object"),
                        }

                        # Add to coordinate queue for dora output
                        self.coordinate_queue.put(json.dumps(coord_data))

                        return jsonify(
                            {
                                "status": "success",
                                "action": "pick",
                                "result": result,
                                "coordinates": {"x": center_x, "y": center_y},
                                "label": bbox.get("label", "object"),
                            }
                        )
                    else:
                        return jsonify(
                            {"status": "error", "message": "No pick targets found"}
                        )

                except Exception as e:
                    print(f"[LocalAnnotationInterface] Error parsing pick result: {e}")
                    return jsonify(
                        {"status": "error", "message": "Failed to parse pick result"}
                    )

            except Exception as e:
                print(f"[LocalAnnotationInterface] Error handling pick: {e}")
                return jsonify({"status": "error", "message": str(e)})

        @self.app.route("/place", methods=["POST"])
        def handle_place():
            try:
                if self.current_image is None:
                    return jsonify({"status": "error", "message": "No image available"})
                crop_box_place = (
                    235,
                    290,
                    305,
                    380,
                )
                image = self.current_image
                result = self.planner.plan_next_move(image, crop_box=crop_box_place)

                # Parse planner result to get coordinates for uv_data
                try:
                    parsed_result = self.planner._parse_json(result)
                    bounding_boxes = json.loads(parsed_result)

                    if bounding_boxes:
                        bbox = bounding_boxes[0]
                        box_coords = bbox.get("box_2d", [0, 0, 0, 0])

                        # Convert normalized coordinates to pixel coordinates
                        height, width = self.image_height, self.image_width
                        abs_y1 = int(box_coords[0] / 1000 * height)
                        abs_x1 = int(box_coords[1] / 1000 * width)
                        abs_y2 = int(box_coords[2] / 1000 * height)
                        abs_x2 = int(box_coords[3] / 1000 * width)

                        # Calculate center point
                        center_x = int((abs_x1 + abs_x2) / 2)
                        center_y = int((abs_y1 + abs_y2) / 2)

                        # Create uv_data format with action type
                        coord_data = {
                            "action_type": "place",
                            "intersectionPoint": {"x": center_x, "y": center_y},
                            "label": bbox.get("label", "empty_cell"),
                        }

                        # Add to coordinate queue for dora output
                        self.coordinate_queue.put(json.dumps(coord_data))

                        return jsonify(
                            {
                                "status": "success",
                                "action": "place",
                                "result": result,
                                "coordinates": {"x": center_x, "y": center_y},
                                "label": bbox.get("label", "empty_cell"),
                            }
                        )
                    else:
                        return jsonify(
                            {"status": "error", "message": "No place targets found"}
                        )

                except Exception as e:
                    print(f"[LocalAnnotationInterface] Error parsing place result: {e}")
                    return jsonify(
                        {"status": "error", "message": "Failed to parse place result"}
                    )

            except Exception as e:
                print(f"[LocalAnnotationInterface] Error handling place: {e}")
                return jsonify({"status": "error", "message": str(e)})

        @self.app.route("/reset", methods=["POST"])
        def handle_reset():
            try:
                # Clear current image
                self.current_image = None

                # Clear image queue
                while not self.image_queue.empty():
                    try:
                        self.image_queue.get_nowait()
                    except queue.Empty:
                        break

                # Clear coordinate queue
                while not self.coordinate_queue.empty():
                    try:
                        self.coordinate_queue.get_nowait()
                    except queue.Empty:
                        break

                # Immediately send reset signals to downstream nodes
                try:
                    self.node.send_output("reset_image", pa.array([True]))
                    print("[LocalAnnotationInterface] Reset: Sent immediate reset signals")
                except Exception as reset_send_error:
                    print(f"[LocalAnnotationInterface] Error sending reset signals: {reset_send_error}")

                print("[LocalAnnotationInterface] Reset: Cleared all data")
                return jsonify(
                    {"status": "success", "message": "Interface reset successfully"}
                )

            except Exception as e:
                print(f"[LocalAnnotationInterface] Error handling reset: {e}")
                return jsonify({"status": "error", "message": str(e)})

    def image_to_base64(self, image):
        """Convert numpy image to base64 string"""
        try:
            # Ensure image is in uint8 format
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)

            # Convert RGB to BGR for OpenCV
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Encode image
            _, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            image_base64 = base64.b64encode(buffer).decode("utf-8")
            return f"data:image/png;base64,{image_base64}"

        except Exception as e:
            print(f"[LocalAnnotationInterface] Error encoding image: {e}")
            return None

    def update_image(self, image):
        """Update the current image for display"""
        try:
            # Update image dimensions
            if len(image.shape) >= 2:
                self.image_height, self.image_width = image.shape[:2]

            # Store the current image (this was missing!)
            self.current_image = image.copy()

            # Convert to base64 for web display
            image_data = self.image_to_base64(image)
            if image_data:
                # Since queue maxsize=1, we can simply put the image
                # If queue is full, it will be automatically replaced
                try:
                    # Clear any existing image first
                    try:
                        self.image_queue.get_nowait()
                    except queue.Empty:
                        pass
                    # Add the new image
                    self.image_queue.put_nowait(image_data)
                except queue.Full:
                    # This shouldn't happen with maxsize=1
                    pass

        except Exception as e:
            print(f"[LocalAnnotationInterface] Error updating image: {e}")

    def run_flask_server(self):
        """Run Flask server in a separate thread"""
        try:
            self.app.run(
                host=self.host, port=self.port, debug=False, use_reloader=False
            )
        except Exception as e:
            print(f"[LocalAnnotationInterface] Flask server error: {e}")

    def run(self):
        """Main dora node loop"""
        # Start Flask server in background thread
        flask_thread = threading.Thread(target=self.run_flask_server, daemon=True)
        flask_thread.start()

        # Wait a moment for server to start
        time.sleep(1)
        print(
            f"[LocalAnnotationInterface] Interface ready at http://{self.host}:{self.port}"
        )
        print("[LocalAnnotationInterface] Node outputs:")
        print(
            "  - uv_data: User click coordinates and AI pick/place coordinates with action types"
        )

        for event in self.node:
            if event["type"] == "INPUT":
                event_id = event["id"]

                if event_id == "image":
                    # Update displayed image
                    image = event["value"].to_numpy()
                    shape = event["metadata"]["shape"]
                    image = image.reshape(shape)

                    self.update_image(image)

                elif event_id == "tick":
                    # Send any queued coordinates
                    try:
                        while not self.coordinate_queue.empty():
                            uv_data = self.coordinate_queue.get_nowait()
                            print(f"UV data: {uv_data}")
                            self.node.send_output("uv_data", pa.array([uv_data]))
                    except queue.Empty:
                        pass

                elif event_id == "stop":
                    break

        print("[LocalAnnotationInterface] Node stopped")


# HTML template for the annotation interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Local Annotation Interface</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f0f0f0;
        }
        .container {
            max-width: 1600px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        .image-container {
            text-align: center;
            border: 2px solid #ddd;
            border-radius: 5px;
            padding: 20px;
            background-color: #fafafa;
            margin-bottom: 20px;
        }
        #annotationImage {
            max-width: 100%;
            max-height: 70vh;
            cursor: crosshair;
            border: 1px solid #ccc;
            border-radius: 5px;
        }
        .info {
            margin-top: 20px;
            margin-bottom: 20px;
            padding: 20px;
            background-color: #e8f4f8;
            border-radius: 5px;
            border-left: 4px solid #3498db;
            font-size: 16px;
        }
        .coordinates {
            margin-top: 15px;
            font-family: monospace;
            font-size: 16px;
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            border: 1px solid #e9ecef;
        }
        .status {
            margin-top: 15px;
            padding: 12px;
            border-radius: 5px;
            display: none;
            font-size: 16px;
        }
        .status.success {
            background-color: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        .status.error {
            background-color: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        ul {
            margin: 10px 0;
            padding-left: 20px;
        }
        li {
            margin: 8px 0;
        }
        .button-container {
            text-align: center;
            margin: 20px 0;
            padding: 20px;
            background-color: #f8f9fa;
            border-radius: 5px;
            border: 1px solid #e9ecef;
        }
        .action-button {
            padding: 12px 30px;
            margin: 0 15px;
            font-size: 18px;
            font-weight: bold;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            min-width: 120px;
        }
        .pick-button {
            background-color: #28a745;
            color: white;
        }
        .pick-button:hover {
            background-color: #218838;
            transform: translateY(-2px);
        }
        .place-button {
            background-color: #007bff;
            color: white;
        }
        .place-button:hover {
            background-color: #0056b3;
            transform: translateY(-2px);
        }
        .action-button:disabled {
            background-color: #6c757d;
            cursor: not-allowed;
            transform: none;
        }
        .reset-button {
            background-color: #fd7e14;
            color: white;
        }
        .reset-button:hover {
            background-color: #e8630e;
            transform: translateY(-2px);
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Local Annotation Interface</h1>
        
        <div class="info">
            <strong>Instructions:</strong>
            <ul>
                <li>Click anywhere on the image to add annotation points</li>
                <li>Use PICK button for AI to detect objects to pick up</li>
                <li>Use PLACE button for AI to detect where to place objects</li>
                <li>Use RESET button to clear the screen and all outputs</li>
                <li>All coordinates are sent via uv_data output with action types</li>
            </ul>
        </div>
        
        <div class="image-container">
            <img id="annotationImage" src="" alt="Click to load image..." onclick="handleImageClick(event)">
        </div>
        
        <div class="button-container">
            <button id="pickButton" class="action-button pick-button" onclick="handlePickAction()">
                🤏 PICK
            </button>
            <button id="placeButton" class="action-button place-button" onclick="handlePlaceAction()">
                📍 PLACE
            </button>
            <button id="resetButton" class="action-button reset-button" onclick="handleResetAction()">
                🔄 RESET
            </button>
        </div>
        
        <div class="coordinates">
            <strong>Last Click:</strong> <span id="lastClick">None</span><br>
            <strong>Pixel Coordinates:</strong> <span id="uvCoords">None</span>
        </div>
        
        <div id="status" class="status"></div>
    </div>

    <script>
        let imageUpdateInterval;
        
        function updateImage() {
            fetch('/get_image')
                .then(response => response.json())
                .then(data => {
                    if (data.image) {
                        document.getElementById('annotationImage').src = data.image;
                    }
                })
                .catch(error => {
                    console.error('Error fetching image:', error);
                });
        }
        
        function handleImageClick(event) {
            const img = event.target;
            const rect = img.getBoundingClientRect();
            
            // Calculate click position relative to the displayed image
            let x = (event.clientX - rect.left) * (img.naturalWidth / rect.width);
            let y = (event.clientY - rect.top) * (img.naturalHeight / rect.height);
            
            // Ensure coordinates are within image bounds
            x = Math.max(0, Math.min(x, img.naturalWidth - 1));
            y = Math.max(0, Math.min(y, img.naturalHeight - 1));
            
            // Send click coordinates to server
            fetch('/click', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({x: x, y: y})
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    document.getElementById('lastClick').textContent = 
                        `(${Math.round(x)}, ${Math.round(y)})`;
                    document.getElementById('uvCoords').textContent = 
                        `(${data.pixel_x}, ${data.pixel_y})`;
                    
                    showStatus('Point added successfully!', 'success');
                } else {
                    showStatus('Error: ' + data.message, 'error');
                }
            })
            .catch(error => {
                console.error('Error sending click:', error);
                showStatus('Error sending click coordinates', 'error');
            });
        }
        
        function showStatus(message, type) {
            const statusDiv = document.getElementById('status');
            statusDiv.textContent = message;
            statusDiv.className = 'status ' + type;
            statusDiv.style.display = 'block';
            
            setTimeout(() => {
                statusDiv.style.display = 'none';
            }, 3000);
        }
        
        function handlePickAction() {
            const pickButton = document.getElementById('pickButton');
            pickButton.disabled = true;
            
            fetch('/pick', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    showStatus(`Pick: ${data.label} at (${data.coordinates.x}, ${data.coordinates.y})`, 'success');
                } else {
                    showStatus('Pick error: ' + data.message, 'error');
                }
            })
            .catch(error => {
                console.error('Error executing pick:', error);
                showStatus('Error executing pick action', 'error');
            })
            .finally(() => {
                pickButton.disabled = false;
            });
        }
        
        function handlePlaceAction() {
            const placeButton = document.getElementById('placeButton');
            placeButton.disabled = true;
            
            fetch('/place', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    showStatus(`Place: ${data.label} at (${data.coordinates.x}, ${data.coordinates.y})`, 'success');
                } else {
                    showStatus('Place error: ' + data.message, 'error');
                }
            })
            .catch(error => {
                console.error('Error executing place:', error);
                showStatus('Error executing place action', 'error');
            })
            .finally(() => {
                placeButton.disabled = false;
            });
        }

        function handleResetAction() {
            const resetButton = document.getElementById('resetButton');
            resetButton.disabled = true;

            fetch('/reset', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    showStatus(data.message, 'success');
                    // Clear image and coordinates on the client side
                    document.getElementById('annotationImage').src = '';
                    document.getElementById('lastClick').textContent = 'None';
                    document.getElementById('uvCoords').textContent = 'None';
                } else {
                    showStatus('Reset error: ' + data.message, 'error');
                }
            })
            .catch(error => {
                console.error('Error executing reset:', error);
                showStatus('Error executing reset action', 'error');
            })
            .finally(() => {
                resetButton.disabled = false;
            });
        }
        
        // Start updating images
        imageUpdateInterval = setInterval(updateImage, 100); // 10 FPS
        
        // Initial image load
        updateImage();
    </script>
</body>
</html>
"""


def main():
    interface = LocalAnnotationInterface()
    interface.run()


if __name__ == "__main__":
    main()
