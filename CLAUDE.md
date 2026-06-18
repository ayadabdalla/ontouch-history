# CLAUDE.md — OnTouch Codebase Guide

## What this repo is

**OnTouch** is a touch-first robotics research framework. The primary domain is tactile sensing and perception for manipulation. Vision and 3D perception are supporting infrastructure — independently reusable but subordinate to tactile experiments.

Package: `ontouch` v0.1.0 (editable install via `pyproject.toml`).

---

## Module map

```
core/               math primitives (transforms, geometry, pointcloud, image)
touch/            PRIMARY DOMAIN — tactile sensor ABCs and implementations
hardware/           raw device I/O — cameras, robot, gripper (no ABCs, no domain knowledge)
perception/         segmentation, 3D pose/reconstruction, feature matching ABCs + impls
pipeline/           Stage ABC + Pipeline engine (Pipes-and-Filters) + concrete stages
collection/         experiment orchestration and data collection scripts (free-form apps)
evaluation/         tactile experiment evaluation scripts
config/             ComponentRegistry — YAML key → class mapping
visualization/      display-only utilities
tests/              pytest suite mirroring module structure
```

---

## Dependency direction (strict — never reverse these)

```
touch/ ←→ hardware/cameras/      (sibling domains, both independent)
    ↑               ↑
perception/     hardware/
    ↑               ↑
  core/           core/
```

- `touch/` owns `TactileSensorInterface` — the primary domain ABC
- `hardware/cameras/` owns `CameraInterface` — cameras are complementary hardware in this touch-first repo, so their ABC lives in hardware rather than a separate domain layer
- `perception/` owns its own ABCs (`StreamingSegmenterInterface`, `PoseTrackerInterface`, `ObjectPoseInterface`, `FeatureMatcherInterface`) — independently reusable, consumed by tactile experiments
- `hardware/robot/` and `hardware/gripper/` are pure drivers — no ABCs
- `core/` is depended on by everyone; depends on nothing in this repo

---

## Key ABCs and their implementations

### TactileSensorInterface (`touch/base.py`)

```python
class TactileSensorInterface(ABC):
    def __init__(preprocessing: Optional[PreprocessingInterface] = None)
    def connect() -> None          # abstract
    def disconnect() -> None       # abstract
    def _get_raw_frame() -> np.ndarray   # abstract
    def get_serial() -> str        # abstract
    def get_frame() -> np.ndarray  # applies preprocessing if set
```

Preprocessing is injected at construction (Strategy pattern). Concrete implementations live in `touch/real/` (DIGIT) and `touch/virtual/`.

### PreprocessingInterface (`touch/preprocessing/base.py`)

```python
class PreprocessingInterface(ABC):
    def apply(raw: np.ndarray) -> np.ndarray   # abstract
```

Implementations split by sensor modality:
- `touch/preprocessing/optical/` — background subtraction, normalization, deformation (for DIGIT/GelSight)
- `touch/preprocessing/magnetic/` — force calibration, field normalization (for XELA etc.)

### CameraInterface (`hardware/cameras/base.py`)

```python
class CameraInterface(ABC):
    def initialize_stream(**kwargs) -> None
    def get_image_from_stream(frame_index: int = 0) -> Optional[np.ndarray]
    def get_aligned_rgbd() -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]
    def get_intrinsics() -> CameraIntrinsics
    def stop_stream() -> None
```

`CameraIntrinsics` stores `fx, fy, ppx, ppy, k1, k2, p1, p2, k3` (note: principal point attributes are `ppx`/`ppy`, not `cx`/`cy`) and supports dict-like access.

### Perception ABCs (`perception/base.py`, exported from `perception/__init__.py`)

```python
class StreamingSegmenterInterface(ABC):
    def initialize(frame: np.ndarray, **kwargs) -> None
    def update(frame: np.ndarray) -> Optional[np.ndarray]   # returns binary mask [H, W]
    def reset() -> None

class PoseTrackerInterface(ABC):
    def update(observation: Any, **kwargs) -> np.ndarray    # returns 4×4 pose
    def reset() -> None

class ObjectPoseInterface(ABC):
    stateful: bool = False
    def update(*, color, mask, depth, **kwargs) -> ObjectPoseResult
    def reset() -> None

@dataclass
class ObjectPoseResult:
    pose_matrix: np.ndarray   # 4×4, camera frame
    mesh: Optional[Any]       # present for reconstruction backends (SAM3D)
    extras: Dict[str, Any]

class FeatureMatcherInterface(ABC):
    def match(img0: np.ndarray, img1: np.ndarray, **kwargs) -> np.ndarray  # [N, 4] float32
```

Implementations: `perception/segmentation/` (SAM2, SAM3), `perception/threed/` (ICP tracker, SAM3D pose estimator, RGBD pose estimator, static reconstructor), `perception/feature_matching/` (RoMa, CoTracker).

### Stage / Pipeline (`pipeline/base.py`, exported from `pipeline/__init__.py`)

```python
class Stage(ABC):
    def initialize() -> None       # called once before run
    def teardown() -> None         # called once after run
    def process(ctx: PipelineContext) -> None   # raise StageSkip to skip frame

class Pipeline:
    def add(stage: Stage) -> Pipeline           # chainable
    def run(target_fps, duration_sec, on_frame) -> None          # online blocking
    def run_offline(frames, on_result) -> List[PipelineContext]  # batch offline
```

`PipelineContext` is a shared dataclass carrying: `color`, `depth`, `depth_scale`, `mask`, `pose`, `depth_patches`, `tactile_frames`, `force`, `metrics`, `extras`. Stages communicate only via context — never directly.

Raise `StageSkip` inside `process()` to skip the current frame (like `continue`) without stopping the pipeline.

Concrete stages in `pipeline/stages.py`: `CaptureStage → SegmentStage → PoseStage → RenderStage → PredictStage → ControlStage → LogStage → RecordStage`.

### ComponentRegistry (`config/registry.py`, exported from `config/__init__.py`)

```python
registry = ComponentRegistry()   # global singleton

registry.register('camera.orbbec', OrbbecCamera)
registry.build('camera.orbbec', **kwargs)   # instantiates
@registry.add('seg.sam2')                   # decorator form
class SAM2Segmenter: ...
```

Pre-registered keys (lazy-loaded, silently skipped if deps missing):
- Cameras: `camera.orbbec`, `camera.realsense`
- Sensors: `sensor.digit`, `sensor.digit.remote`
- Segmentation: `seg.sam2`, `seg.sam3`
- 3D reconstruction/pose: `recon.icp`, `recon.sam3d`
- Pose tracking: `track.icp`
- Feature matching: `match.roma`, `match.cotracker`
- Preprocessing: `prep.bg_sub`, `prep.normalize`, `prep.deformation`, `prep.force_cal`, `prep.field_norm`

---

## core/ reference

All pure math — no hardware deps. Import directly from submodule files.

| File | Key functions |
|------|--------------|
| `core/transforms.py` | `rt2hom`, `mat2quat`, `hom2tq`, `qua2mat`, `np_quat_to_scipy_quat`, `eulertoquat`, `inverse_transform`, `pos_orn_to_matrix`, `matrix_to_pos_orn` |
| `core/geometry.py` | `calculate_intrinsic_matrix(cam_fovy, resolution)` — MuJoCo convention (negated fx) |
| `core/pointcloud.py` | `make_o3d_intrinsics`, `depth_color_mask_to_rgbd`, `twodpixels_to_pcd_indices`, `point_cloud_info`, `rgbd_to_pcd` |
| `core/image.py` | `frame_to_bgr_image`, `frame_to_rgb_image` — OrbbecSDK VideoFrame → numpy; handles RGB/BGR/YUYV/MJPG/I420/NV12/NV21/UYVY |

---

## hardware/ layout

Raw device drivers only. No domain ABCs.

```
hardware/cameras/base.py           CameraInterface ABC + CameraIntrinsics
hardware/cameras/orbbec.py         Orbbec camera driver
hardware/cameras/realsense.py      RealSense camera driver
hardware/cameras/scripts/          stream_orbbec.py, stream_orbbec_rgbd.py, stream_realsense_rgbd.py
hardware/cameras/calibration/      hand_eye.py (parse_marker_to_camera, compute_fixed_extrinsics, compute_wrist_camera_extrinsics)
hardware/cameras/calibration/scripts/   hand-eye optimization + kalibr scripts
hardware/robot/                    Franka arm driver + FCI parser + RPC client
hardware/gripper/                  Franka gripper driver + scripts
```

---

## touch/ layout

```
touch/base.py                         TactileSensorInterface ABC
touch/preprocessing/base.py           PreprocessingInterface ABC
touch/preprocessing/optical/          bg_sub, normalize, deformation
touch/preprocessing/magnetic/         force_cal, field_norm
touch/real/digit.py                   DigitSensor (TactileSensorInterface — wraps digit-interface submodule)
touch/real/digit_rpc_client.py        RemoteDigitSensor (TactileSensorInterface — fetches frames from a remote RPC server)
touch/real/scripts/
  digit_rpc_server.py                  DigitRPCServer — runs on the USB-connected machine; streams frames over XML-RPC
touch/virtual/mock/mock_digit.py      MockDigitSensor (TactileSensorInterface — serves Tacto-rendered images)
touch/virtual/physics/                empty placeholder — TACTO-MuJoCo simulation not yet implemented
touch/virtual/model_based/vision2touch/   D2T pipeline (depth → predicted tactile)
  ├── depth_patch/                       DepthPatchRenderer + rendering utils (camera, gripper, object, robot, math)
  ├── models/base.py                     D2TModel ABC (nn.Module subclass — input [B,C,H,W] → output [B,3,H,W])
  ├── models/__init__.py                 ARCH_REGISTRY dict + exports D2TModel, UNet
  ├── models/unet.py                     UNet(D2TModel) — ConvBNReLU, DoubleConv, UNet
  ├── inference/d2t_inference.py         D2TInference (arch-agnostic: loads via ARCH_REGISTRY, predict/predict_numpy/predict_loader)
  ├── utils/d2t_utils.py                 set_seed, ensure_dir, psnr (shared training + eval utilities)
  └── scripts/                           run_d2t_inference.py, train_unet.py, gen_touched_depth_patch_real_to_sim.py
touch/force/sparsh/
  force_estimator.py                   SparshForceEstimator — loads Sparsh ForceFieldModule, runs force-field prediction
  digit_force_estimation.py            SparshForceController — multi-sensor PD controller using Sparsh force estimates
  digit_inputs.py                      SparshInputBuilder + compute_diff — image preprocessing for Sparsh inputs
touch/dataset/
  discovery.py                          RecordingPaths dataclass + DiscoveryProtocol (Protocol) + discover_interactive_controller()
  d2t_dataset.py                        D2TDataset (PyTorch Dataset — discovery-backed, contact-filtered depth-to-touch pairs)
  splits.py                             frozen instance-level train/val/test splits: load_split, split_instances, make_instance_discovery
  cfg/d2t_split_fruits.yaml             FROZEN split file (seed-0 draw, checked in) — the artifact of record; never re-draw
  __init__.py                           exports: DiscoveryProtocol, RecordingPaths, discover_interactive_controller, D2TDataset, split helpers
  scripts/                              extract_dataset.py, draw_d2t_split.py (one-time split draw), render_d2t_contact_depth_patches.py, etc.
```

---

## perception/ layout

```
perception/base.py                      ABCs: StreamingSegmenterInterface, PoseTrackerInterface,
                                               ObjectPoseInterface, FeatureMatcherInterface + ObjectPoseResult
perception/segmentation/
  sam2.py                               SAM2Segmentator (StreamingSegmenterInterface)
  sam3.py                               SAM3Segmentator (StreamingSegmenterInterface)
  scripts/                              run_sam2_offline.py, run_sam3_offline.py (README in scripts/)
perception/threed/
  icp_tracker.py                        OnlinePoseTracker (PoseTrackerInterface base),
                                          SingleObjectPoseTracker (concrete, FPFH global init + ICP)
  rgbd_object_pose_estimator.py         RGBDObjectPoseEstimator (ObjectPoseInterface — wraps ICP tracker)
  sam3d_pose_estimator.py               SAM3DPoseEstimator (ObjectPoseInterface — calls SAM3D external pipeline)
  static_object_reconstructor.py        StaticObjectReconstructor (multi-view RGBD → mesh, no ABC)
  o3d_utils.py                          ContinuousO3DViewer, pick_reference_indices
  sam3d_utils.py                        SAM3D helper utilities
  scripts/                              icp_track_recordings, measure_object, reconstruct_object_multiview,
                                          record_conical_scan
  scripts/sam3d/                        sam3d_* batch scripts (infer, export, merge variants)
perception/feature_matching/
  roma.py                               RoMaMatcher (FeatureMatcherInterface — pairwise use)
  roma_session.py                       RoMaSession (interactive: click UI, push to CoTracker)
  roma_utils.py                         RoMa helper utilities
  cotracker.py                          CoTrackerMatcher (FeatureMatcherInterface — two-frame use)
  cotracker_session.py                  CoTrackerSession (streaming: ingest_frame, draw_overlays)
```

---

## pipeline/ layout

```
pipeline/base.py                       Stage ABC, Pipeline, PipelineContext, StageSkip
pipeline/stages.py                     Concrete stages: Capture→Segment→Pose→Render→Predict→Control→Log→Record
```

---

## evaluation/ layout

```
evaluation/static_grasping/            Static grasping evaluation scripts (D2T, TACTO-MuJoCo)
```

---

## Docker

The primary development workflow uses VS Code Dev Containers (`.devcontainer/devcontainer.json`) running the **GPU image** (`ontouch:latest`, CUDA 12.6, Ubuntu 24.04, Python 3.12):

```bash
DOCKER_BUILDKIT=1 docker build --ssh default -t ontouch:latest -f Dockerfile.ontouch.gpu .
```

Build the image first, then open in VS Code → "Reopen in Container". The devcontainer:
- Runs with `--gpus all` and `--group-add 992` (host render group on Ubuntu — adjust `runArgs` if yours differs)
- Bind-mounts the workspace at `/ontouch` (edits are live immediately); the venv at `/opt/ontouch` is never shadowed
- Bind-mounts machine-specific dataset drives (`/d2t_data`, `/mnt/dataset_drive/ayad`) — edit the `mounts` array for your machine
- Stores the venv in named volume `ontouch-gpu-venv` (seeded from the image, persists across rebuilds — delete it with `docker volume rm ontouch-gpu-venv` before rebuilding when `requirements_gpu.txt` changes)
- Stores VS Code server state in named volume `ontouch-gpu-vscode-server` (extensions persist across rebuilds)
- Re-runs `pip install -e /ontouch` once on first container creation (`postCreateCommand`)

To run the same image outside the devcontainer:

```bash
docker run --rm -it --gpus all --privileged --group-add render \
  -v $(pwd):/ontouch -v /dev:/dev ontouch:latest bash
```

A CPU-only `Dockerfile.ontouch.cpu` exists but is not wired to the devcontainer, and its `requirements-cpu.txt` is not checked in — the GPU image is the supported path.

**Orbbec depth engine requires GPU render access** — the depth engine uses EGL/OpenGL and needs `/dev/dri/renderD128` (group `render`, mode `0660`). Always pass `--group-add render` on `docker run` (the devcontainer already adds the render group via `runArgs`). Without it you get `retCode204 / Depth engine create and initialize failed`.

**flash_attn version conflict (SAM3D vs. Sparsh)** — `sam3d_objects` hard-pins `flash-attn==2.8.3`; xformers (pulled in by Sparsh) only certifies `2.7.1–2.7.4` and raises `ImportError: Requires Flash-Attention version >=2.7.1,<=2.7.4 but got 2.8.3` at *import time* (the guard lives in `xformers/ops/fmha/flash.py`, not in Sparsh). Resolved by keeping 2.8.3 and setting `XFORMERS_IGNORE_FLASH_VERSION_CHECK=1` (xformers' built-in escape hatch) — declared as `ENV` in `Dockerfile.ontouch.gpu` and `containerEnv` in `.devcontainer/devcontainer.json`. The override only bypasses the import check; it's safe here because our Sparsh force path does not dispatch to the xformers flash backend. If you ever route Sparsh attention through that backend, re-verify or downgrade flash_attn to 2.7.4.

`.dockerignore` excludes caches, virtual envs, data directories, model weights, and recordings — mounted at runtime or fetched separately, not baked into the image.

---

## Tests

Mirror the module structure under `tests/`:

```
tests/test_core/                        test_transforms.py, test_pointcloud.py, test_geometry.py
tests/test_touch/                     test_preprocessing_optical.py, test_preprocessing_magnetic.py
tests/test_config/                      ComponentRegistry tests
tests/test_pipeline/                    Pipeline + Stage tests
tests/test_perception/                  Perception ABC implementation tests
```

---

## Key design decisions

- **No mocks on hardware tests** — integration tests hit real device or simulation; mocks caused prod divergence historically.
- **StageSkip not exceptions** — frame-level control flow uses `StageSkip`; real errors propagate normally.
- **Preprocessing via injection** — never subclass `TactileSensorInterface` to add preprocessing; inject a `PreprocessingInterface` instead.
- **Registry keys are namespaced strings** — `"camera.orbbec"` not `"orbbec"`. New components must follow `domain.name` convention.
- `i2t_model.py` was deleted (superseded by D2T UNet; last W&B run Nov 2025).
- `OnlineObjectReconstructor` was dissolved — PCD building moved to `core/pointcloud.py`, viewer wiring to pipeline stages.
- Camera ABC and implementations both live in `hardware/cameras/` — there is no separate `modalities/vision/` layer.
- **D2T model layer is now architecture-agnostic** — `D2TModel` (`models/base.py`) is the ABC; `UNet` is the first impl; `ARCH_REGISTRY` maps string keys to classes; checkpoints store `arch` + `arch_kwargs` so `D2TInference` can restore any registered architecture.
- **`unet_inference.py` / `unet_utils.py` renamed to `d2t_inference.py` / `d2t_utils.py`** — `UNetInference` → `D2TInference`. Import paths changed; update any script that imported from the old names.
- **`ontouch_dataset.py` deleted** — replaced by `discovery.py` + `d2t_dataset.py`. Dataset loading is now split: `DiscoveryProtocol` / `RecordingPaths` decouple filesystem layout from the dataset class; swap in a custom discovery function to support a different collection format.
- **`D2TDataset` is discovery-backed** — pass a `source` path (or list) and a `DiscoveryProtocol`; defaults to `discover_interactive_controller`. Supports per-side sampling, contact filtering, background subtraction, and optional Turbo colormap encoding.
- **D2T evaluation uses frozen instance-level splits, never random sample splits** — consecutive frames are near-duplicates, so sample-level splits leak. The split file (`touch/dataset/cfg/d2t_split_fruits.yaml`, drawn once by `draw_d2t_split.py` with seed 0) pins val/test instance names; `train_d2t.py` consumes it via `split.file`, supports leave-one-type-out folds (`split.holdout_type`, driven by `run_d2t_loto_cv.py`) and the one-shot final evaluation (`split.eval_test`). The frozen `test` role instances appear in no training run, no CV fold — touched exactly once at the end.
- **Remote DIGIT via XML-RPC** — `RemoteDigitSensor` is a drop-in replacement for `DigitSensor` for deployments where the sensor is on a different machine. The server (`digit_rpc_server.py`) runs on the USB-connected host; the client connects over HTTP. Both satisfy `TactileSensorInterface` — callers never branch on local vs. remote. Registry key: `sensor.digit.remote`.
- **Remote DIGIT is tuned for online (low-latency) use** — the server uses HTTP/1.1 keep-alive (one persistent TCP connection instead of a fresh handshake per frame — critical behind `socat ...,fork`), a threaded request handler with `TCP_NODELAY`, `logRequests=False`, and encodes JPEG once per captured frame in the stream loop (cached + a monotonic `seq`, signalled via a `threading.Condition`). The client runs a background prefetch thread by default (`prefetch=True`) that caches the latest decoded frame, so `get_frame()` is a non-blocking cache read — the consumer's control-loop rate is decoupled from link RTT. Pass `prefetch=False` for synchronous one-round-trip-per-call behavior.
- **Remote DIGIT prefetch uses a server-side long-poll** — the prefetch thread calls `get_frame_jpeg_after(last_seq, timeout_ms)`, which blocks server-side until `seq > last_seq`, so the client makes exactly **one request per delivered frame** and receives the full capture rate (~60 fps QVGA) at minimum request load. This matters because *over-polling starves the capture loop*: hammering `get_frame_jpeg` flat-out (e.g. the old `prefetch_fps`-paced loop at >100 Hz) drops the server's own production from 60→~32 fps via GIL contention in the single Python process. The client falls back to paced `get_frame_jpeg` polling (capped by `prefetch_fps`) if the server predates `get_frame_jpeg_after` (caught via `xmlrpc.client.Fault`). The server's `disconnect` RPC is **not exposed** — only the server process's own lifecycle tears down the shared stream, so a client disconnecting can't halt streaming for everyone.
- **Sparsh force estimation** — `SparshForceEstimator` (`force_estimator.py`) wraps the Sparsh ForceFieldModule; `SparshForceController` (`digit_force_estimation.py`) runs multi-sensor PD control on top of it. These are separate classes — load the estimator once, pass it to the controller.
- **Robot RPC client is endpoint-configurable** — `RPCClient` (`hardware/robot/rpc_client.py`) resolves its URL as: explicit `server_url` arg > `ONTOUCH_ROBOT_URL` env var > `DEFAULT_ROBOT_URL` (`http://10.42.0.175:9000/RPC2`). Set `ONTOUCH_ROBOT_URL` to re-point the client (e.g. from inside the dev container) without editing code. The server (`scripts/rpc_server.py`, runs on the FCI host, imports `pylibfranka`) binds `0.0.0.0` — for cross-machine/container access its container must **publish** the port (`docker run -p 9000:9000` or `--network=host`); a `0.0.0.0` bind alone is invisible outside the robot container. From the dev container, egress to the robot LAN works via bridge NAT (a closed port shows as a connect timeout, not "network unreachable"). Note: the per-script hardcoded URLs in `hardware/robot/scripts/` predate the env var and still override it.

---

## What's still in progress (as of May 2026)

- `collection/` and `evaluation/` scripts are still monolithic — natural next step is deeper Pipeline refactor.
- `touch/virtual/physics/` — TACTO-MuJoCo simulation placeholder, not yet implemented.
- Additional D2T architectures beyond UNet — `ARCH_REGISTRY` is wired; adding a new arch requires registering in `models/__init__.py` and implementing `D2TModel`.
