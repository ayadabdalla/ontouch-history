# Troubleshooting

## W&B upgrade breaks SAM 3D

Upgrading `wandb` (needed when training D2T) breaks the `sam3d_objects` dependencies.

## GUI windows do not open (X forwarding)

Run `xhost +local:docker` on the host so the container can connect to the X server.

## Exposing a server in a container to the host

Forward the port with `socat` on the host:

```bash
socat TCP-LISTEN:9100,fork TCP:<container-ip>:9100 &
```

Find `<container-ip>` with `docker inspect <container_name>`.

## `ssh-add -l` in the devcontainer says "The agent has no identities"

The container's `SSH_AUTH_SOCK` relays to the ssh-agent that the VS Code Server process on the host had at startup, which is not necessarily the agent in the terminal where you ran `ssh-add`. On hosts with several agents (e.g. `/run/user/<uid>/openssh_agent` and `/tmp/ssh-*/agent.<pid>`), the key can end up in the wrong one.

Find the socket VS Code Server uses, on the host:

```bash
pgrep -af vscode-server | head -5
tr '\0' '\n' < /proc/<PID>/environ | grep SSH_AUTH_SOCK
```

Load the key into that socket:

```bash
SSH_AUTH_SOCK=/run/user/<uid>/openssh_agent ssh-add ~/.ssh/id_ed25519
```

The relay is live, so `ssh-add -l` in the container picks it up without a restart.

## `ModuleNotFoundError: No module named 'pkg_resources'` (SAM 3 import)

`sam3`'s `model_builder.py` imports `pkg_resources`, which `setuptools` 81+ no longer ships. Downgrade in the venv:

```bash
pip install "setuptools<81"
```

This fixed it locally (83.0.0 → 80.10.2) but is not yet verified against the rest of the stack (`sam3d_objects`, kaolin, …), so it is not pinned in the Dockerfile.
