from hardware.robot.franka_rpc_client import FrankaRPCClient

robot = FrankaRPCClient()  # endpoint from ONTOUCH_ROBOT_URL

print(robot.call('set_gripper_width', float(0.08)))
