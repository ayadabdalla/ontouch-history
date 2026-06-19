import os
import xmlrpc.client

# Default robot RPC endpoint. Override with ONTOUCH_ROBOT_URL so the same code runs
# in-container / across machines without editing hardcoded IPs (e.g. in the dev
# container set ONTOUCH_ROBOT_URL=http://10.42.0.175:9000/RPC2).
DEFAULT_ROBOT_URL = os.environ.get("ONTOUCH_ROBOT_URL", "http://10.42.0.175:9000/RPC2")

class FrankaRPCClient:
    def __init__(self, server_url=None):
        self.server_url = server_url or DEFAULT_ROBOT_URL
        self.proxy = xmlrpc.client.ServerProxy(self.server_url, allow_none=True)

    def call(self, method_name, *args):
        if not hasattr(self.proxy, method_name):
            raise AttributeError(f"Remote server has no method named '{method_name}'")

        method = getattr(self.proxy, method_name)
        try:
            result = method(*args)
            return result
        except xmlrpc.client.Fault as err:
            print(f"A fault occurred: {err.faultCode} {err.faultString}")
            raise
        except xmlrpc.client.ProtocolError as err:
            print(f"Protocol error: {err.url} {err.errcode} {err.errmsg}")
            raise
        except Exception as err:
            raise

    def close(self):
        if hasattr(self.proxy, '_ServerProxy__close'):
            self.proxy._ServerProxy__close()

if __name__ == "__main__":
    robot = FrankaRPCClient("http://10.42.0.175:9000/RPC2")
    try:
        print(robot.call("get_pose_matrix"))
        print(robot.call("set_cartesian_position", {"position":[0.563, -0.0323, 0.2513],"orientation": [3.13, -0.0036, -0.0215]}))
    finally:
        robot.close()
