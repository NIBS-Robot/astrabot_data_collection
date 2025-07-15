# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os
from scipy.spatial.transform import Rotation
from rerun_base import RerunBaseNode

class RerunTfVisNode(RerunBaseNode):
    def __init__(self, name: str):
        super().__init__(name)
        
        
    def run(self):
        # rr.init("visualization", spawn=True)
        
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    transform = event["value"]
                    shape = event["metadata"]
                    self.log_data(self.idx, transform, shape)
                    self.idx += 1
            elif event["id"] == "stop":   
                print("[Server] Exit server dora node.")
                break

    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        """Log transform to rerun visualization.
        
        Args:
            frame_idx: Index of the frame in sequence
            transform: 4x4 homogeneous transformation matrix as numpy array
            name: Name of the transform
        
        Raises:
            ValueError: If transform is None or has invalid dimensions
        """
        rr.set_time_sequence("frame_idx", idx)
        data = np.array(data[0].as_py())
        shape = np.array(metadata["shape"])
        data = data.reshape(shape)
        if data is None:
            raise ValueError("Transform cannot be None")
        
        if data.shape == (4, 4):
            # Extract rotation matrix and translation vector
            rotation = data[:3, :3]
            translation = data[:3, 3]
        elif data.shape == (7,):
            translation = data[:3]
            rotation = Rotation.from_quat(data[3:]).as_matrix()
        elif data.shape == (6,):
            translation = data[:3]
            rotation = Rotation.from_euler('ZYX', data[3:], degrees=False).as_matrix()
        else:
            raise ValueError(f"Invalid transform shape: {data.shape}")
        
        # Log the transform
        rr.log(f"transforms/world/{self.name}", 
               rr.Transform3D(
                   translation=translation,
                   rotation=rotation,
                   from_parent=True
               ))

if __name__ == "__main__":
    node = RerunTfVisNode(name=os.getenv("TF_NAME"))
    node.run()