#!/usr/bin/env python3
"""
ssh_tunnel_relay.py — userspace "GatewayPorts": re-expose a localhost-only SSH reverse
tunnel on a public port. Run ON THE BASTION (the forward target is 127.0.0.1).

Setup:
    # on the robot machine — reverse-tunnel the RPC server onto the bastion:
    ssh -N -R 9001:<robot-host>:9000 user@<bastion>

    # on the bastion — re-expose the loopback tunnel endpoint on a public port:
    python3 bastion_proxy.py                       # 0.0.0.0:9002 -> 127.0.0.1:9001

    # on the dev container — point the robot client at the proxy:
    ONTOUCH_ROBOT_URL=http://<bastion>:9002/RPC2 \
        python -c "from hardware.robot.franka_rpc_client import FrankaRPCClient; \
                   print(FrankaRPCClient().call('get_pose_matrix'))"

--forward-to MUST match ssh -R's listen port (9001); --listen is what the dev
container dials. If the bastion's sshd has `GatewayPorts yes`, this proxy is unnecessary.
0.0.0.0:9002 exposes UNAUTHENTICATED robot-control RPC — limit with --listen-host or
a firewall off a trusted VPN. Stdlib only, so it runs on a bare bastion.
"""

import argparse
import socket
import threading


def _pump(src, dst):
    """Copy bytes one direction until EOF/error, then tear both sockets down."""
    try:
        while True:
            data = src.recv(4096)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for sock in (src, dst):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


def _handle(client, target_host, target_port):
    """Open the upstream (tunnel) connection and splice it to the client both ways."""
    upstream = socket.socket()
    try:
        upstream.connect((target_host, target_port))
    except OSError as err:
        # Upstream is almost always the ssh -R loopback listener. A refusal here means
        # the tunnel is down or --forward-to does not match ssh's listen port.
        print(f"  upstream connect to {target_host}:{target_port} failed: {err}")
        client.close()
        return
    threading.Thread(target=_pump, args=(client, upstream), daemon=True).start()
    threading.Thread(target=_pump, args=(upstream, client), daemon=True).start()


def main():
    parser = argparse.ArgumentParser(
        description="Re-expose a localhost-only SSH reverse tunnel on a public port "
                    "(userspace GatewayPorts). Run on the bastion.",
    )
    parser.add_argument("--listen-host", default="0.0.0.0",
                        help="Interface to bind the public listener (default 0.0.0.0; "
                             "use a specific VPN IP to limit exposure).")
    parser.add_argument("--listen", type=int, default=9002,
                        help="Public port the dev box connects to (default 9002).")
    parser.add_argument("--forward-to-host", default="127.0.0.1",
                        help="Host of the tunnel endpoint to relay to (default "
                             "127.0.0.1 — must stay loopback unless the ssh -R "
                             "endpoint lives elsewhere).")
    parser.add_argument("--forward-to", type=int, default=9001,
                        help="Port the ssh -R tunnel listens on (default 9001). MUST "
                             "match ssh's reverse-forward port.")
    args = parser.parse_args()

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.listen_host, args.listen))
    server.listen(5)
    print(f"Proxy: {args.listen_host}:{args.listen} -> "
          f"{args.forward_to_host}:{args.forward_to}")

    try:
        while True:
            client, addr = server.accept()
            print(f"  accept {addr[0]}:{addr[1]}")
            _handle(client, args.forward_to_host, args.forward_to)
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.close()


if __name__ == "__main__":
    main()
