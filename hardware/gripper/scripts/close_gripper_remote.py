from hardware.robot.franka_rpc_client import FrankaRPCClient

# robot = FrankaRPCClient("http://10.42.0.175:8079/RPC2") #TODO:: use config file
robot = FrankaRPCClient('http://172.17.0.1:9002/RPC2') #TODO:: use config file

print(robot.call('set_gripper_width', float(0.08)))
