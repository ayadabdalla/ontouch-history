from hardware.robot.rpc_client import RPCClient

robot = RPCClient("http://10.42.0.175:9000/RPC2") #TODO:: use config file
print(robot.call('set_gripper_width', float(1)))