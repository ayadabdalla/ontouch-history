import sys
from scipy.optimize import minimize
import numpy as np
import os
import json
from core.transforms import (
    inverse_transform,
    matrix_to_pos_orn,
    pos_orn_to_matrix,
)
from hardware.robot.robot import (
    WORLD_to_ROBOTTWO,
)

# script configurations
calibration_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(f"Calibration directory: {calibration_dir}")
camera_name = "d405_hand_mounted"

Ts_marker_board_in_camera = []
Ts_tcp_in_robot = []

# in a directory load all the json files
directory_path =f"/home/epon04yc/ontouch/data/calibration/d405_hand_mounted/rgbd_data_rsd405/scan_20250528_153210"

def get_file_id(filename: str):
    """Extract zero-padded 4-digit ID from filename."""
    base = os.path.basename(filename)
    parts = base.split("_")
    if len(parts) < 2:
        return None
    num_part = parts[-1].split(".")[0]
    return num_part.zfill(4) if num_part.isdigit() else None

def load_data(directory_path):
    annotated_aprilgrid_files = []
    json_files = []

    # Traverse once and collect files
    for root, _, files in os.walk(directory_path):
        for f in files:
            full_path = os.path.join(root, f)
            if f.startswith("annotated_") and f.endswith(".png"):
                annotated_aprilgrid_files.append(full_path)
            elif f.startswith("metadata_") and f.endswith(".json"):
                json_files.append(full_path)

    print(f"Found {len(annotated_aprilgrid_files)} annotated aprilgrid files in {directory_path}")
    print(f"Found {len(json_files)} JSON robot data files in {directory_path}")

    # Get valid IDs from annotated images
    valid_ids = {get_file_id(f) for f in annotated_aprilgrid_files if get_file_id(f)}

    # Filter JSON files by ID
    json_files = [f for f in json_files if get_file_id(f) in valid_ids]
    print(f"Filtered to {len(json_files)} JSON robot data files that match the annotated aprilgrid files")

    # Load JSON data
    json_data = [json.load(open(f)) for f in json_files]
    print(f"Loaded {len(json_data)} JSON files from {directory_path}")

    # Extract robot poses
    robot_cartesian_poses = [
        data["robot_cartesian_pose"]
        for data in json_data
        if "robot_cartesian_pose" in data
    ]
    robot_cartesian_poses = np.array(robot_cartesian_poses)
    print(f"robot_cartesian_poses shape: {robot_cartesian_poses.shape}")

    # Extract camera-to-board poses
    camera_board_poses = [
        data["kalibr_detection"]["camera_to_board_transform"]
        for data in json_data
        if "kalibr_detection" in data and "camera_to_board_transform" in data["kalibr_detection"]
    ]
    camera_board_poses = np.array(camera_board_poses)
    print(f"camera_board_poses shape: {camera_board_poses.shape}")

    return robot_cartesian_poses, camera_board_poses
robot_cartesian_poses, camera_board_poses = load_data(directory_path)

c_T_ms = camera_board_poses
r_T_hs = robot_cartesian_poses
def pose_loss(a, b):
    a_T_b = inverse_transform(a).dot(b)
    rel_pos, rel_orn = matrix_to_pos_orn(a_T_b)
    return np.sqrt((rel_pos**2).sum()) * 50 + np.sqrt((rel_orn**2).sum())

def fun(x):
    # Extract camera-to-hand and marker-to-robot transformations
    h_T_c = pos_orn_to_matrix(x[:3], x[3:7])
    r_T_m = pos_orn_to_matrix(x[7:10], x[10:14])
    
    losses = []
    for r_T_h, c_T_m in zip(r_T_hs, c_T_ms):
        # Compute predicted marker-to-camera transformation
        h_T_r = inverse_transform(r_T_h)
        c_T_h = inverse_transform(h_T_c)
        c_T_m_pred = c_T_h.dot(h_T_r).dot(r_T_m)
        
        # Use your existing pose_loss function
        loss = pose_loss(c_T_m, c_T_m_pred)
        losses.append(loss)
    
    return np.mean(losses)


# # Set bounds - position can vary, orientation (quaternion) should be normalized
bnds = np.ones((14, 2))
bnds[:, 0] = -np.inf  # No lower bound on positions
bnds[:, 1] = np.inf   # No upper bound on positions
# For quaternion components (indices 3-6 and 10-13)
for i in [3,4,5,6,10,11,12,13]:
    bnds[i, 0] = -1.0
    bnds[i, 1] = 1.0

# Initial guess
init = np.zeros(14)
# Initialize camera pose (h_T_c)
init[0] = 0  # x position
init[1] = 0  # y position
init[2] = 0  # z position
init[3:7] = [0, 0, 0, 1]  # identity quaternion

# Initialize marker_board pose (r_T_m)
init[7] = 0   # x position
init[8] = 0   # y position
init[9] = 0   # z position
init[10:14] = [0, 0, 0, 1]  # identity quaternion

print(f"Initial loss: {fun(init)}")

# Add constraint for quaternion normalization
constraints = [
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker_board orientation
]

res = minimize(
    fun, init, method='SLSQP', 
    bounds=bnds, 
    constraints=constraints,
    tol=1e-8, 
    options={'maxiter': 10000}
)

# Extract results
h_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
r_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])

print("Optimization results:")
print(f"camera in robot base transform:\n{h_T_c}")
print(f"marker_board in TCP transform:\n{r_T_m}")

os.makedirs(f"{calibration_dir}/data/{camera_name}", exist_ok=True)
np.save(
    f"{calibration_dir}/data/{camera_name}/hand_T_camera_transform_{camera_name}_fr4",
    h_T_c,
    allow_pickle=True,
)
np.save(
    f"{calibration_dir}/data/{camera_name}/robot_T_marker_transform_{camera_name}_fr4",
    r_T_m,
    allow_pickle=True,
)

# run it again initializing the camera pose with the result of the previous optimization
init = np.zeros(14)
# Initialize camera pose (h_T_c)
init[0] = h_T_c[0, 3]  # x position
init[1] = h_T_c[1, 3]  # y position
init[2] = h_T_c[2, 3]  # z position
init[3:7] = res.x[3:7] # orientation quaternion
# Initialize marker_board pose (r_T_m)
init[7] = r_T_m[0, 3]  # x position
init[8] = r_T_m[1, 3]  # y position
init[9] = r_T_m[2, 3]  # z position
init[10:14] = res.x[10:14] # orientation quaternion
print(f"Initial loss: {fun(init)}")
# Add constraint for quaternion normalization
constraints = [
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker_board orientation
]
res = minimize(
    fun, init, method='SLSQP', 
    bounds=bnds, 
    constraints=constraints,
    tol=1e-8, 
    options={'maxiter': 10000}
)
# Extract results
h_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
r_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])
print("Optimization results:")
print(f"camera in hand transform:\n{h_T_c}")
print(f"marker_board in robot transform:\n{r_T_m}")
# Save the transforms
np.save(
    f"{calibration_dir}/data/{camera_name}/hand_T_camera_transform_{camera_name}_fr4",
    h_T_c,
    allow_pickle=True,
)
np.save(
    f"{calibration_dir}/data/{camera_name}/robot_T_marker_transform_{camera_name}_fr4",
    r_T_m,
    allow_pickle=True,
)