# OnTouch

**OnTouch** is a touch-first robotics research framework for tactile sensing and perception in manipulation. Vision and 3D perception are supporting infrastructure — independently reusable but subordinate to tactile experiments.

> If you find this code useful, a mention or citation is appreciated.

---

## Architecture

```
core/               Math primitives — transforms, geometry, pointcloud, image
touch/              PRIMARY DOMAIN — tactile sensor ABCs and implementations
hardware/           Raw device I/O — cameras, robot, gripper
perception/         Segmentation, 3D pose/reconstruction, feature matching
pipeline/           Stage ABC + Pipeline engine (Pipes-and-Filters) + concrete stages
collection/         Experiment orchestration and data collection scripts
evaluation/         Tactile experiment evaluation scripts
config/             ComponentRegistry — YAML key → class mapping
visualization/      Display-only utilities
tests/              pytest suite mirroring module structure
```

**Dependency direction:**
```
touch/      hardware/cameras/
    ↑               ↑
perception/     hardware/
    ↑               ↑
  core/           core/
```

---

## Installation

Docker is the supported installation path. The primary image is GPU-enabled, built from `Dockerfile.ontouch.gpu` (CUDA 12.6, Ubuntu 24.04, Python 3.12). All dependencies — including private SSH repos — are installed into an isolated venv at `/opt/ontouch` at build time.

**Prerequisites:** Docker with BuildKit, NVIDIA container toolkit, and an SSH key with access to the private dependency repos (co-tracker, digit-interface, sparsh).

```bash
git clone --recurse-submodules git@github.com:ayadabdalla/ontouch.git
cd ontouch
```

**Build:**

The build fetches private GitHub repos via SSH forwarding. Before building, make sure your SSH agent is running and has your GitHub key loaded:

```bash
eval $(ssh-agent -s)
ssh-add ~/.ssh/id_ed25519   # or id_rsa — whichever key is authorized on GitHub
```

```bash
DOCKER_BUILDKIT=1 docker build \
  --ssh default \
  -t ontouch:latest \
  -f Dockerfile.ontouch.gpu .
```

The image compiles several CUDA extensions (SAM-2 real-time, pytorch3d, kaolin). `TORCH_CUDA_ARCH_LIST` controls which GPU architecture they target and defaults to `8.9` (Ada Lovelace — RTX 40xx). Override it at build time for a different GPU:

```bash
# RTX 3090 / 30xx (Ampere sm_86)
DOCKER_BUILDKIT=1 docker build --ssh default --build-arg TORCH_CUDA_ARCH_LIST="8.6" -t ontouch:latest -f Dockerfile.ontouch.gpu .
```

Common values: `7.5` (Turing, RTX 20xx), `8.0` (A100), `8.6` (RTX 30xx), `8.9` (RTX 40xx), `9.0` (H100). Semicolon-separated lists are accepted (`"8.6;8.9"`) but increase compile time.

**Run:** The primary workflow is the VS Code devcontainer — see [Devcontainer](#devcontainer-vs-code) below.

`.dockerignore` excludes Python caches, virtual envs, data directories (`data/`, `runs/`), model weights, and recordings — mount large assets at runtime rather than baking them into the image.

### Devcontainer (VS Code)

The devcontainer (`.devcontainer/devcontainer.json`) is the primary development workflow. Build the image first as shown above, then open the repo in VS Code and choose **Reopen in Container**. The container starts with `--gpus all` and the host render group added (group id `992` on Ubuntu — adjust `runArgs` if yours differs). You can also add "--network=host" to route the host packets through docker.

The devcontainer uses named Docker volumes so that VS Code extensions persist across container rebuilds:

- `ontouch-gpu-vscode-server` → `~/.vscode-server` (VS Code extensions)

The `mounts` array bind-mounts machine-specific dataset drives (e.g. `/d2t_data`) — edit those paths for your machine.

After running the container, run the following command:
- `sudo chown -R vscode:vscode /opt/ontouch/`
then
- `pip install -e .` in `/ontouch`

---

## Troubleshooting

WANDB upgrade crashes sam3d dependencies, but is important when training D2T

### GUI windows not opening (X forwarding)

Run `xhost +local:docker` on the host to allow the container to connect to the X server.

### Exposing servers from a Docker container to the host

If the server is running inside a container, forward the port to the host with `socat` (run on the host):

```bash
socat TCP-LISTEN:9100,fork TCP:172.17.0.2:9100 &
```

`172.17.0.2` is the default container IP on the Docker bridge — check with `docker inspect <container_name>` if it differs.

### `ssh-add -l` inside the devcontainer says "The agent has no identities"

The container's `SSH_AUTH_SOCK` relays to whatever ssh-agent the VS Code Server process on the host had at startup — not necessarily the agent in the terminal where you ran `ssh-add`. Hosts with more than one ssh-agent running (e.g. a persistent one at `/run/user/<uid>/openssh_agent` alongside a per-session forwarded one at `/tmp/ssh-*/agent.<pid>`) can end up with the key loaded into the wrong one.

Find which socket VS Code Server actually has, on the host (not inside the container):

```bash
pgrep -af vscode-server | head -5
tr '\0' '\n' < /proc/<PID>/environ | grep SSH_AUTH_SOCK
```

Then load the key into that socket explicitly:

```bash
SSH_AUTH_SOCK=/run/user/<uid>/openssh_agent ssh-add ~/.ssh/id_ed25519
```

The relay is live, so no container or window restart is needed — `ssh-add -l` inside the container should pick it up immediately.

### `ModuleNotFoundError: No module named 'pkg_resources'` (SAM3 import)

`sam3`'s `model_builder.py` does `import pkg_resources` at runtime. Recent `setuptools` releases (81+) dropped the bundled `pkg_resources` module, so a venv with a newer `setuptools` breaks this import on any `from perception.segmentation.sam2 import ...` (it re-exports `sam3` internally).

Workaround — downgrade setuptools in the venv:

```bash
pip install "setuptools<81"
```

This fixed it locally (`setuptools` 83.0.0 → 80.10.2), but **not yet verified against the rest of the stack** (sam3d_objects, kaolin, etc. all touch `pkg_resources`/`setuptools` in their build steps — see `Dockerfile.ontouch.gpu`). Not yet baked into the Dockerfile pending that check; re-run a full build/import smoke test before pinning it there.

---

## Key Interfaces

### Tactile Sensor — `touch/base.py`

```python
from touch.base import TactileSensorInterface
from touch.real.digit import DigitSensor
from touch.preprocessing.optical.background import BackgroundSubtraction

sensor = DigitSensor(serial="YOUR_SERIAL", preprocessing=BackgroundSubtraction())
sensor.connect()
frame = sensor.get_frame()   # preprocessed numpy frame
sensor.disconnect()
```

Preprocessing is injected at construction — never subclass to add it.

### Remote DIGIT Sensor — `touch/real/digit_rpc_client.py`

When the DIGIT is physically connected to a different machine, use `RemoteDigitSensor` as a drop-in replacement. It satisfies `TactileSensorInterface` exactly — callers never branch on local vs. remote.

**On the sensor machine** — run the RPC server:

```bash
python touch/real/scripts/digit_rpc_server.py --serial D12345 --port 9100
```

**On the client machine:**

```python
from touch.real.digit_rpc_client import RemoteDigitSensor

sensor = RemoteDigitSensor(host="192.168.1.10", port=9100)
sensor.connect()
frame = sensor.get_frame()   # np.ndarray — identical to local DigitSensor
sensor.disconnect()
```

Or via the registry:

```python
sensor = registry.build("sensor.digit.remote", host="192.168.1.10")
```

### Camera — `hardware/cameras/base.py`

```python
from hardware.cameras.orbbec import OrbbecCamera

cam = OrbbecCamera()
cam.initialize_stream()
color, depth, depth_scale = cam.get_aligned_rgbd()
intrinsics = cam.get_intrinsics()   # .fx, .fy, .ppx, .ppy
cam.stop_stream()
```

### Segmentation — `perception/segmentation/`

```python
from perception.segmentation.sam2 import SAM2Segmentator

seg = SAM2Segmentator()
seg.initialize(first_frame, point=[[cx, cy]], label=[1])
mask = seg.update(next_frame)   # binary [H, W]
```

### 3D Pose Tracking — `perception/threed/`

```python
from perception.threed.rgbd_object_pose_estimator import RGBDObjectPoseEstimator

estimator = RGBDObjectPoseEstimator(mesh_path="object.obj", intrinsics=intrinsics)
result = estimator.update(color=color, mask=mask, depth=depth)
pose_4x4 = result.pose_matrix   # camera frame
```

### Feature Matching — `perception/feature_matching/`

```python
from perception.feature_matching.roma import RoMaMatcher

matcher = RoMaMatcher()
matches = matcher.match(img0, img1)   # [N, 4] float32 — (x0,y0,x1,y1)
```

### Pipeline — `pipeline/`

```python
from pipeline import Pipeline, PipelineContext
from pipeline.stages import CaptureStage, SegmentStage, PoseStage, LogStage

pipeline = (
    Pipeline()
    .add(CaptureStage(camera=cam))
    .add(SegmentStage(segmenter=seg))
    .add(PoseStage(estimator=estimator))
    .add(LogStage())
)

pipeline.run(target_fps=30, duration_sec=60)
```

Stages communicate only via `PipelineContext` — never directly. Raise `StageSkip` inside `process()` to skip a frame without stopping the pipeline.

### ComponentRegistry — `config/`

```python
from config import registry

cam = registry.build("camera.orbbec")
seg = registry.build("seg.sam2")
tracker = registry.build("track.icp", mesh_path="object.obj")
```

Pre-registered keys: `camera.orbbec`, `camera.realsense`, `sensor.digit`, `sensor.digit.remote`, `seg.sam2`, `seg.sam3`, `recon.icp`, `recon.sam3d`, `track.icp`, `match.roma`, `match.cotracker`, `prep.bg_sub`, `prep.normalize`, `prep.deformation`, `prep.force_cal`, `prep.field_norm`.

---

## Hardware Setup

### Robot server

Configure `hardware/robot/cfg/robot_config.yaml`:

```yaml
robot_ip: "ROBOT_IP"
port: 8080
desk_username: "YOUR_USERNAME"
desk_password: "YOUR_PASSWORD"
```

Start the RPC server on the robot PC:

```bash
python hardware/robot/scripts/rpc_server.py
```

Connect from any machine:

```python
from hardware.robot.rpc_client import RPCClient

robot = RPCClient(url="http://ROBOT_IP:8080/RPC2")
pose = robot.get_cartesian_pose()
robot.home_robot()
```

### Submodules

| Submodule | Purpose |
|-----------|---------|
| `digit-interface` | USB driver for DIGIT tactile sensor |
| `pyorbbecsdk` | Python bindings for Orbbec SDK v2 (RGB-D cameras) |

---

## Testing

```bash
pytest                        # all tests
pytest -m "not hardware"      # skip tests requiring physical devices
pytest -m "not hardware and not slow"   # CI-safe subset
```

---

## Module Reference

| Module | Key classes |
|--------|------------|
| `touch/base.py` | `TactileSensorInterface` |
| `touch/preprocessing/base.py` | `PreprocessingInterface` |
| `touch/real/digit.py` | `DigitSensor` |
| `touch/real/digit_rpc_client.py` | `RemoteDigitSensor` — drop-in remote sensor over XML-RPC |
| `touch/real/scripts/digit_rpc_server.py` | `DigitRPCServer` — runs on the USB-connected machine |
| `touch/virtual/mock/mock_digit.py` | `MockDigitSensor` |
| `touch/virtual/model_based/vision2touch/` | D2T depth→tactile pipeline |
| `touch/force/sparsh/force_estimator.py` | `SparshForceEstimator` |
| `touch/force/sparsh/digit_force_estimation.py` | `SparshForceController` |
| `hardware/cameras/base.py` | `CameraInterface`, `CameraIntrinsics` |
| `hardware/cameras/orbbec.py` | `OrbbecCamera` |
| `hardware/cameras/realsense.py` | `RealSenseCamera` |
| `hardware/robot/rpc_client.py` | `RPCClient` |
| `hardware/robot/desk_pylibfranka.py` | `Desk` — Franka Desk interface |
| `perception/base.py` | `StreamingSegmenterInterface`, `PoseTrackerInterface`, `ObjectPoseInterface`, `FeatureMatcherInterface` |
| `perception/segmentation/sam2.py` | `SAM2Segmentator` |
| `perception/segmentation/sam3.py` | `SAM3Segmentator` |
| `perception/threed/icp_tracker.py` | `SingleObjectPoseTracker` |
| `perception/threed/rgbd_object_pose_estimator.py` | `RGBDObjectPoseEstimator` |
| `perception/threed/static_object_reconstructor.py` | `StaticObjectReconstructor` |
| `perception/feature_matching/roma.py` | `RoMaMatcher` |
| `perception/feature_matching/cotracker.py` | `CoTrackerMatcher` |
| `pipeline/base.py` | `Stage`, `Pipeline`, `PipelineContext`, `StageSkip` |
| `pipeline/stages.py` | `CaptureStage`, `SegmentStage`, `PoseStage`, `RenderStage`, `PredictStage`, `ControlStage`, `LogStage`, `RecordStage` |
| `core/transforms.py` | `rt2hom`, `mat2quat`, `hom2tq`, `pos_orn_to_matrix`, `matrix_to_pos_orn` |
| `core/pointcloud.py` | `rgbd_to_pcd`, `make_o3d_intrinsics`, `depth_color_mask_to_rgbd` |
| `config/registry.py` | `ComponentRegistry` |

---

## References

- **RoMa**: Robust Dense Feature Matching.
  Edstedt et al. (2023). *RoMa: Robust Dense Feature Matching*. arXiv:2305.15404.
  [Project Page](https://parskatt.github.io/RoMa/)

- **SAM 2**: Segment Anything in Images and Videos.
  Ravi et al. (2024). arXiv:2408.00714.
  [GitHub](https://github.com/facebookresearch/sam2)

- **CoTracker**: It is Better to Track Together.
  Karaev et al. (2023). arXiv:2307.07635.
  [Project Page](https://co-tracker.github.io/)

- **Sparsh**: Self-supervised touch representations for vision-based tactile sensing.
  Higuera et al. (2024). arXiv:2410.24090.
  [GitHub](https://github.com/facebookresearch/sparsh)

- **DIGIT**: A Novel Design for a Low-Cost Compact High-Resolution Tactile Sensor.
  Lambeta et al. (2020). *IEEE RA-L*, 5(3), 3838–3845.
  [GitHub](https://github.com/facebookresearch/digit-interface)

- **Tacto**: A Fast, Flexible, and Open-source Simulator for High-Resolution Vision-based Tactile Sensors.
  Wang et al. (2020). arXiv:2012.08495.
  [GitHub](https://github.com/facebookresearch/tacto)
