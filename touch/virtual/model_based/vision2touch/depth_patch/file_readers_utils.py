import os
def recording_root_from_traj(traj_path: str) -> str:
    # .../extracted_recording_xxx/robot_joint_states/robot_joint_states.npy -> .../extracted_recording_xxx
    d = os.path.dirname(traj_path)            # robot_joint_states
    root = os.path.dirname(d)                 # extracted_recording_xxx
    return root