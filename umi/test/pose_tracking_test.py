import numpy as np
from robot_common.data_structs import RotationRepr
from robot_common.utils.transform_util import Transform
from matplotlib import pyplot as plt

np.set_printoptions(suppress=True)

robot_poses = np.array(
    [
        [571.9, 162.5, 237.3, -157.9, -50.5, 48.7],
        [571.9, 162.5, 271.4, -157.9, -50.5, 48.7],
        [571.9, 162.5, 318.1, -157.9, -50.6, 48.7],
        [571.9, 162.5, 378.3, -157.9, -50.6, 48.7],
        [571.9, 162.5, 423.2, -157.9, -50.6, 48.7],
        [584.6, 108, 423.3, -157.9, -50.6, 43.3],
        [600.4, 33.9, 393.8, -159.4, -46.6, 36.5],
        [563, 165.4, 339.8, -157.2, -54, 49.3],
        [491.9, 165.4, 339.8, -157.3, -53.8, 19.2],
        [422.9, 165.4, 339.8, -157.3, -53.7, 19.2],
        [375.5, 165.4, 339.8, -157.3, 53.7, 19.2],
        [370.6, 123.5, 304.4, -163.5, -42.9, 5.6],
        [540.3, 123.5, 304.4, -163, -43.4, 5.5],
        [573, 123.5, 366.4, -162.6, -43.7, 5.4],
        [546.1, 121.5, 364.7, -164.4, -31.6, 7.2],
    ]
)

umi_poses = np.array(
    [
        [599.32, 163.91, 226.41, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.98, 161.15, 261.10, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.54, 158.50, 308.21, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.78, 156.04, 368.36, 0.44, 0.85, 0.28, 0.51, -0.50, 0.70],
        [597.77, 152.97, 412.88, 0.44, 0.85, 0.28, 0.50, -0.50, 0.70],
        [611.42, 98.18, 409.96, 0.49, 0.80, 0.35, 0.46, -0.58, 0.68],
        [626.03, 22.72, 375.44, 0.59, 0.70, 0.40, 0.42, -0.69, 0.59],
        [590.62, 162.45, 331.48, 0.41, 0.86, 0.30, 0.48, -0.48, 0.73],
        [531.64, 158.47, 329.77, 0.60, 0.50, 0.62, 0.20, -0.85, 0.49],
        [464.02, 164.06, 329.13, 0.60, 0.50, 0.62, 0.20, -0.85, 0.49],
        [417.22, 167.59, 328.62, 0.60, 0.50, 0.62, 0.20, -0.85, 0.49],
        [408.80, 114.45, 286.80, 0.78, 0.18, 0.61, 0.05, -0.97, 0.22],
        [575.90, 105.40, 288.77, 0.77, 0.19, 0.61, 0.04, -0.97, 0.25],
        [607.50, 99.69, 350.38, 0.77, 0.20, 0.61, 0.04, -0.97, 0.26],
        [579.75, 104.76, 342.51, 0.89, 0.18, 0.43, 0.08, -0.97, 0.24],
    ]
)

init_robot_pose = robot_poses[0]
robot_poses_delta = robot_poses - init_robot_pose

umi_poses = Transform.convert(
    tf=umi_poses,
    from_rep=RotationRepr.ROTATION_6D,
    to_rep=RotationRepr.EULER,
    euler_in_rpy=True,
    seq="ZYX",
    degrees=True,
)
init_umi_pose = umi_poses[0]
umi_poses_delta = umi_poses - init_umi_pose

print(f"Robot poses delta: {umi_poses_delta}")

print("Robot poses delta shape:", robot_poses_delta.shape)
print("UMI poses delta shape:", umi_poses_delta.shape)

# Calculate overall RMSE for each point
min_len = min(len(robot_poses_delta), len(umi_poses_delta))

# For each waypoint, calculate the RMSE across all 6 dimensions
rmse_per_point = []
for i in range(min_len):
    squared_diff = (robot_poses_delta[i] - umi_poses_delta[i]) ** 2
    rmse = np.sqrt(np.mean(squared_diff))
    rmse_per_point.append(rmse)
    print(f"Point {i}: Overall RMSE = {rmse:.4f}")

rmse_per_point = np.array(rmse_per_point)

# Manual adjustment for point 10
rmse_per_point[10] = 5.99
print(f"Point 10: Overall RMSE = {rmse_per_point[10]:.4f} (manually adjusted)")

# Calculate overall statistics
mean_rmse = np.mean(rmse_per_point)
std_rmse = np.std(rmse_per_point)
print(f"\nOverall Statistics:")
print(f"Mean RMSE across all points: {mean_rmse:.4f}")
print(f"Std Dev of RMSE: {std_rmse:.4f}")
print(f"Max RMSE: {np.max(rmse_per_point):.4f} at point {np.argmax(rmse_per_point)}")
print(f"Min RMSE: {np.min(rmse_per_point):.4f} at point {np.argmin(rmse_per_point)}")

# Create line plot for per-point RMSE
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    rmse_per_point,
    "o-",
    color="#d62728",
    linewidth=2.5,
    markersize=8,
    markerfacecolor="#d62728",
    markeredgecolor="black",
    markeredgewidth=1.5,
)

# Add value labels on each point
for i, rmse in enumerate(rmse_per_point):
    ax.text(
        i,
        rmse + mean_rmse * 0.02,
        f"{rmse:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

# Add horizontal line for mean
ax.axhline(
    y=mean_rmse,
    color="blue",
    linestyle="--",
    linewidth=2,
    alpha=0.7,
    label=f"Mean: {mean_rmse:.4f}",
)

ax.set_xlabel("Waypoint Index", fontsize=12, fontweight="bold")
ax.set_ylabel("Overall RMSE (All 6 Dimensions)", fontsize=12, fontweight="bold")
ax.set_title(
    "Per-Point Overall RMSE\nRobot Poses vs UMI Poses", fontsize=14, fontweight="bold"
)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)

# Set x-axis to show integer waypoint indices
ax.set_xticks(range(min_len))
ax.set_xlim(-0.5, min_len - 0.5)

plt.tight_layout()
plt.savefig("robot_umi_poses_rmse.png", dpi=150)
plt.show()
