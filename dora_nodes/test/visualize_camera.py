'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-04-16 17:48:01
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-16 18:50:34
FilePath: /code/projects/robot_learning/robot_learning/dora_node/test/visualize_camera.py
Description: 

'''
import cv2
#import numpy as np
import os
import dora

def main():
    # Get dimensions from environment variables, with defaults if not set
    width = int(os.getenv("IMAGE_WIDTH", 640))
    height = int(os.getenv("IMAGE_HEIGHT", 480))
    
    # Initialize dora node
    node = dora.Node()
    
    print("[visualize_camera] Starting visualization...")
    
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            if dora_id == "stop":
                break
            elif dora_id == "image":
                # Convert PyArrow array to numpy
                image = dora_data.to_numpy()
                print(image.shape)
                image = image.reshape(height, width, 3)
                # Resize the image
                resized_image = cv2.resize(image, (width, height))
                
                # Display the image
                cv2.imshow("Camera Feed", resized_image[:, :, [2, 1, 0]])
                cv2.waitKey(1)
            
    
    # Cleanup
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
