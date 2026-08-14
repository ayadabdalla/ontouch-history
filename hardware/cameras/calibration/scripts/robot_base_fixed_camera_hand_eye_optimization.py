import sys
from scipy.optimize import minimize
import numpy as np
import os
from core.transforms import (
    inverse_transform,
    matrix_to_pos_orn,
    pos_orn_to_matrix,
)
from omegaconf import OmegaConf

# script configurations
calibration_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(f"Calibration directory: {calibration_dir}")
cfg = OmegaConf.load(f"{calibration_dir}/cfg/camera_extrinsics_optimizer.yaml")
camera_name = cfg.camera_name
os.makedirs(f"{calibration_dir}/data/{camera_name}", exist_ok=True)

Ts_marker_board_in_camera = []
Ts_tcp_in_robot = []

# get all files that start with "image_transform_"
camera_files = [
    f for f in os.listdir(f"{calibration_dir}/data/{camera_name}")
    if f.startswith("image_transform_") and f.endswith(".npy")
]
# get all files that start with "pose_"
robot_files = [
    f for f in os.listdir(f"{calibration_dir}/data/{camera_name}")
    if f.startswith("pose_") and f.endswith(".npy")
]
# get the files that ends with the same number _number.npy in both lists
for camera_file in camera_files:
    id = camera_file.split("_")[-1].split(".")[0]
    robot_file = f"pose_{id}.npy"
    if robot_file in robot_files:
        T_marker_board_in_camera = np.load(
            f"{calibration_dir}/data/{camera_name}/{camera_file}",
            allow_pickle=True,
        )
        T_tcp_in_robot = np.load(
            f"{calibration_dir}/data/{camera_name}/{robot_file}",
            allow_pickle=True,
        )
        # append the transform to the list
        Ts_marker_board_in_camera.append(T_marker_board_in_camera)
        Ts_tcp_in_robot.append(T_tcp_in_robot)
        print(robot_file)
        print(camera_file)
    else:
        continue
print(f"Loaded {len(Ts_marker_board_in_camera)} transforms from camera to marker board")
print(f"Loaded {len(Ts_tcp_in_robot)} transforms from robot to marker board")
# invert all markers to camera transforms
c_T_ms = Ts_marker_board_in_camera
r_T_hs = Ts_tcp_in_robot
def pose_loss(a, b):
    a_T_b = inverse_transform(a).dot(b)
    rel_pos, rel_orn = matrix_to_pos_orn(a_T_b)
    return np.sqrt((rel_pos**2).sum()) + np.sqrt((rel_orn[3] -1)**2 + rel_orn[1]**2 + rel_orn[2]**2 + rel_orn[0]**2) * 20
    # if flag:
    #     return np.sqrt((rel_orn[3] -1)**2 + rel_orn[1]**2 + rel_orn[2]**2 + rel_orn[0]**2)
    # else:
    #     return np.sqrt((rel_pos**2).sum())

def fun(x):
    # x contains:
    # 0-2: camera position in robot base
    # 3-6: camera orientation in robot base (quaternion)
    # 7-9: marker_board position in robot TCP
    # 10-13: marker_board orientation in robot TCP (quaternion)
    
    # Camera to robot base transform (r_T_c)
    r_T_c = pos_orn_to_matrix(x[:3], x[3:7])
    
    # marker_board to robot TCP transform (h_T_m)
    h_T_m = pos_orn_to_matrix(x[7:10], x[10:14])
    

    
    # Then compare all r_T_m_expected with r_T_m_observed
    losses = []
    for r_T_h, c_T_m in zip(r_T_hs, c_T_ms):
        # For each observation, compute expected marker_board pose in robot base:
        r_T_m_expected = r_T_h.dot(h_T_m)
        # And camera-observed marker_board pose transformed to robot base:
        r_T_m_observed = r_T_c.dot(c_T_m)
        r_T_m_expected = r_T_h.dot(h_T_m)
        r_T_m_observed = r_T_c.dot(c_T_m)
        losses.append(pose_loss(r_T_m_expected,r_T_m_observed))
    
    return np.mean(losses)

# # Set bounds - position can vary, orientation (quaternion) should be normalized
bnds = np.ones((14, 2))
bnds[:, 0] = -2  # No lower bound on positions
bnds[:, 1] = 2   # No upper bound on positions
# For quaternion components (indices 3-6 and 10-13)
for i in [3,4,5,6,10,11,12,13]:
    bnds[i, 0] = -1.0
    bnds[i, 1] = 1.0

# Initial guess
init = np.zeros(14)
# Initialize camera pose (r_T_c) - assuming camera is roughly above the robot looking down with z away from camera lens
init[0] = 0  # x position
init[1] = 0  # y position
init[2] = 0  # z position
init[3:7] = [0, 0, 0, 1]  # identity quaternion

# Initialize marker_board pose (h_T_m) - assuming marker_board is roughly in front of TCP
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
r_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
h_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])

print("Optimization results:")
print(f"camera in robot base transform:\n{r_T_c}")
print(f"marker_board in TCP transform:\n{h_T_m}")

# Save the transforms
np.save(
    f"{calibration_dir}/data/{camera_name}/robotbase_camera_transform_{camera_name}_fr4",
    r_T_c,
    allow_pickle=True,
)
np.save(
    f"{calibration_dir}/data/{camera_name}/tcp_marker_board_transform_{camera_name}_fr4",
    h_T_m,
    allow_pickle=True,
)

# run it again initializing the camera pose with the result of the previous optimization
init = np.zeros(14)
# Initialize camera pose (r_T_c) - assuming camera is roughly above the robot looking down with z away from camera lens
init[0] = r_T_c[0, 3]  # x position
init[1] = r_T_c[1, 3]  # y position
init[2] = r_T_c[2, 3]  # z position
init[3:7] = res.x[3:7] # orientation quaternion
# Initialize marker_board pose (h_T_m) - assuming marker_board is roughly in front of TCP
init[7] = h_T_m[0, 3]  # x position
init[8] = h_T_m[1, 3]  # y position
init[9] = h_T_m[2, 3]  # z position
init[10:14] = res.x[10:14] # orientation quaternion
print(f"Initial loss: {fun(init)}")
# Add constraint for quaternion normalization
constraints = [
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker_board orientation
]
res = minimize(
    fun, init ,method='SLSQP', 
    bounds=bnds, 
    constraints=constraints,
    tol=1e-8, 
    options={'maxiter': 10000}
)
# Extract results
r_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
h_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])
print("Optimization results:")
print(f"camera in robot base transform:\n{r_T_c}")
print(f"marker_board in TCP transform:\n{h_T_m}")
# Save the transforms
print(f"{calibration_dir}/data/{camera_name}/robotbase_camera_transform_{camera_name}_fr4")
np.save(
    f"{calibration_dir}/data/{camera_name}/robotbase_camera_transform_{camera_name}_fr4",
    r_T_c,
    allow_pickle=True,
)
print(f"{calibration_dir}/data/{camera_name}/tcp_marker_board_transform_{camera_name}_fr4")
np.save(
    f"{calibration_dir}/data/{camera_name}/tcp_marker_board_transform_{camera_name}_fr4",
    h_T_m,
    allow_pickle=True,
)