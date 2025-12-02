import numpy as np
from robot_common.data_types import RotationRepr
from robot_common.utils.transform_util import Transform


def test_batched_transforms():
    
    # Dummy rotation6d array:
    tf_euler_maybe_invalid = np.random.randn(2, 2, 6)
    tf = Transform.from_rep(tf_euler_maybe_invalid, from_rep=RotationRepr.EULER, euler_in_rpy=True, seq="ZYX", degrees=False)

    tf_euler = tf.to_rep(RotationRepr.EULER, seq="ZYX", degrees=False, euler_in_rpy=True)
    print("Original Euler: ", tf_euler)
    tf = Transform.from_rep(tf_euler_maybe_invalid, from_rep=RotationRepr.EULER, euler_in_rpy=True, seq="ZYX", degrees=False)
    
    tf_to_rep = tf.to_rep(RotationRepr.EULER, seq="ZYX", degrees=False, euler_in_rpy=True)
    print("Converted Euler: ", tf_to_rep)
    assert np.allclose(tf_to_rep, tf_euler), "Euler conversion consistency check failed"
    
    tf_matrix = tf.to_rep(RotationRepr.MATRIX)
    
    # Convert back to Euler
    tf_recovered_euler = Transform.convert(
        tf_matrix,
        from_rep=RotationRepr.MATRIX,
        to_rep=RotationRepr.EULER,
        seq="ZYX",
        degrees=False,
        euler_in_rpy=True,
    )
    assert np.allclose(tf_recovered_euler, tf_euler), "Euler conversion consistency check failed"


if __name__ == "__main__":
    test_batched_transforms()
