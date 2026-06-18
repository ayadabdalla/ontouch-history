# RPC CLIENT
import os
import xmlrpc.client

# Default robot RPC endpoint. Override with ONTOUCH_ROBOT_URL so the same code runs
# in-container / across machines without editing hardcoded IPs (e.g. in the dev
# container set ONTOUCH_ROBOT_URL=http://10.42.0.175:9000/RPC2).
DEFAULT_ROBOT_URL = os.environ.get("ONTOUCH_ROBOT_URL", "http://10.42.0.175:9000/RPC2")

class RPCClient:
    def __init__(self, server_url=None):
        self.server_url = server_url or DEFAULT_ROBOT_URL
        self.proxy = xmlrpc.client.ServerProxy(self.server_url, allow_none=True)
        
    def call(self, method_name, *args):
        """Call a remote method by name with provided arguments"""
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
            # print(f"Unexpected error: {err}")
            raise
    
    def close(self):
        """Close the connection to the server"""
        if hasattr(self.proxy, '_ServerProxy__close'):
            self.proxy._ServerProxy__close()

# Example usage for client:
if __name__ == "__main__":
    # Create client instance
    robot = RPCClient("http://10.42.0.175:9000/RPC2")
    
    try:
        print(robot.call("get_pose_matrix"))
        print(robot.call("set_cartesian_position", {"position":[0.563, -0.0323, 0.2513],"orientation": [3.13, -0.0036, -0.0215]}))
    finally:
        # Close connection when done
        robot.close()