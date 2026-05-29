import rcsss
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk

ROBOT_IP = "192.168.104.1"
user = 'Abdullah'
pw ='"5MrZ_ve?CK>,L4'
resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
with resource_manger:
    gripper_cfg = rcsss.hw.FHConfig()
    gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
    # set normalized width incrementally to some value
    current_width = gripper.get_normalized_width()
    while current_width > 0.0:
        current_width = gripper.get_normalized_width()
        target_width = current_width - 0.1  # Decrease by 0.1
        gripper.set_normalized_width(target_width)