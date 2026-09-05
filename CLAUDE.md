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
touch/      hardware/cameras/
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
- `touch/preprocessing/optical/` — background subtraction, contact contrast, normalization, deformation (for DIGIT/GelSight)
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
- 3D reconstruction/pose: `recon.icp`, `recon.sam3d`, `recon.foundationpose`
- Pose tracking: `track.icp`
- Feature matching: `match.roma`, `match.cotracker`
- Preprocessing: `prep.bg_sub`, `prep.contact`, `prep.normalize`, `prep.deformation`, `prep.force_cal`, `prep.field_norm`

---

## core/ reference

All pure math — no hardware deps. Import directly from submodule files.

| File | Key functions |
|------|--------------|
| `core/transforms.py` | `rt2hom`, `mat2quat`, `hom2tq`, `qua2mat`, `np_quat_to_scipy_quat`, `eulertoquat`, `inverse_transform`, `pos_orn_to_matrix`, `matrix_to_pos_orn` |
| `core/geometry.py` | `calculate_intrinsic_matrix(cam_fovy, resolution)` — MuJoCo convention (negated fx) |
| `core/pointcloud.py` | `make_o3d_intrinsics`, `depth_color_mask_to_rgbd`, `twodpixels_to_pcd_indices`, `point_cloud_info`, `rgbd_to_pcd` |
| `core/image.py` | `frame_to_bgr_image`, `frame_to_rgb_image` — OrbbecSDK VideoFrame → numpy; handles RGB/BGR/YUYV/MJPG/I420/NV12/NV21/UYVY |
| `core/frame_stream.py` | `open_frame_reader` (seekable file), `open_pickled_frame_stream` (forward-only stream, e.g. a `.npz` member), `ArrayFrameReader`, `peek_npy_header`, `UnsupportedFrameLayout` — frame-at-a-time reads of a per-frame `.npy`; mmap for plain dtypes, pickle opcode walk for object dtypes. Pure numpy/stdlib, which is why it lives here rather than under `perception/` — the extractor needs it and must not pull in open3d/CUDA. |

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
touch/preprocessing/optical/          bg_sub, contact_contrast, normalize, deformation
touch/preprocessing/magnetic/         force_cal, field_norm
touch/real/digit.py                   DigitSensor (TactileSensorInterface — wraps digit-interface submodule)
touch/real/digit_zmq_client.py        RemoteDigitSensor (TactileSensorInterface — subscribes to frames from a remote ZMQ server)
touch/real/scripts/
  digit_zmq_server.py                  DigitZMQServer — runs on the USB-connected machine; publishes frames over ZMQ PUB
  digit_zmq_viewer.py                  Live viewer / liveness probe for a running ZMQ server
  digit_contact_contrast_viewer.py     Live ContactContrast view (local --serial or remote --remote host:port)
                                       (panel drawing shared with visualization/contact_contrast_panel.py)
  visualize_digit_background_subtraction.py   Live absdiff + amplification view (older, simpler filter)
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
  cfg/calibrate_extrinsics_from_first_contact.yaml   config for the extrinsics fine-tune below
  scripts/                              extract_dataset.py, draw_d2t_split.py (one-time split draw), render_d2t_contact_depth_patches.py,
                                          calibrate_extrinsics_from_first_contact.py, etc.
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
  recording_io.py                       shared offline-tracking I/O: recording discovery, depth/mask/metadata
                                          loaders, threed_object.npy writer (used by ICP + FoundationPose scripts)
  icp_tracker.py                        OnlinePoseTracker (PoseTrackerInterface base),
                                          SingleObjectPoseTracker (concrete, FPFH global init + ICP)
  rgbd_object_pose_estimator.py         RGBDObjectPoseEstimator (ObjectPoseInterface — wraps ICP tracker)
  sam3d_pose_estimator.py               SAM3DPoseEstimator (ObjectPoseInterface — calls SAM3D external pipeline)
  foundationpose_pose_estimator.py      FoundationPoseEstimator (ObjectPoseInterface — NVIDIA FoundationPose
                                          render-and-compare; hybrid register/track, frame-local quality gate)
  static_object_reconstructor.py        StaticObjectReconstructor (multi-view RGBD → mesh, no ABC)
  o3d_utils.py                          ContinuousO3DViewer, pick_reference_indices
  sam3d_utils.py                        SAM3D helper utilities
  scripts/                              icp_track_recordings, threed_foundationpose_track_object_offline,
                                          measure_object, reconstruct_object_multiview, record_conical_scan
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
- The venv at `/opt/ontouch` lives in the container's writable layer (no named volume). Install interactively, then `docker commit <container> ontouch:latest` to persist. Keep the Dockerfile in sync as you add things.
- Stores VS Code server state in a per-user named volume (`ontouch-gpu-vscode-server-$USER`) — one volume per user on the machine, avoids conflicts on shared machines while keeping extensions persistent
- Re-runs `pip install -e /ontouch` once on first container creation (`postCreateCommand`)

To run the same image outside the devcontainer:

```bash
docker run --rm -it --gpus all --privileged --group-add render \
  -v $(pwd):/ontouch -v /dev:/dev ontouch:latest bash
```

A CPU-only `Dockerfile.ontouch.cpu` exists but is not wired to the devcontainer, and its `requirements-cpu.txt` is not checked in — the GPU image is the supported path.

**Orbbec depth engine requires GPU render access** — the depth engine uses EGL/OpenGL and needs `/dev/dri/renderD128` (group `render`, mode `0660`). Always pass `--group-add render` on `docker run` (the devcontainer already adds the render group via `runArgs`). Without it you get `retCode204 / Depth engine create and initialize failed`.

**Orbbec depth engine also needs an NVIDIA glvnd EGL vendor manifest, not just the render device** — even with `NVIDIA_DRIVER_CAPABILITIES=all` and the render group, `retCode204` can persist. `nvidia-container-toolkit` mounts the NVIDIA driver's `.so` files into the container at start (`libEGL_nvidia.so.0` etc.) but does **not** mount the glvnd ICD manifest (`10_nvidia.json`) that normally ships with the driver package. Without that manifest, `libglvnd` never learns `libEGL_nvidia.so.0` exists, so every EGL call — including the depth engine's headless request against `/dev/dri/renderD128` — silently resolves through Mesa instead (check with `eglQueryString`/vendor — `Mesa Project` means this is the bug). `Dockerfile.ontouch.gpu` bakes `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` into the image to fix this permanently (that directory isn't touched by the toolkit's runtime mounts, so a build-time file persists across every container start — no devcontainer/runArgs change needed). Unrelated red herring: `eglGetDisplay(EGL_DEFAULT_DISPLAY)` over the forwarded `DISPLAY` resolving to Mesa's `iris`/host-iGPU driver is *expected* — NVIDIA's EGL correctly declines a foreign X11 display it doesn't own; that path only affects GLX/`cv2.imshow`-style rendering, not the depth engine, which talks to the render node directly.

**flash_attn version conflict (SAM3D vs. Sparsh)** — `sam3d_objects` hard-pins `flash-attn==2.8.3`; xformers (pulled in by Sparsh) only certifies `2.7.1–2.7.4` and raises `ImportError: Requires Flash-Attention version >=2.7.1,<=2.7.4 but got 2.8.3` at *import time* (the guard lives in `xformers/ops/fmha/flash.py`, not in Sparsh). Resolved by keeping 2.8.3 and setting `XFORMERS_IGNORE_FLASH_VERSION_CHECK=1` (xformers' built-in escape hatch) — declared as `ENV` in `Dockerfile.ontouch.gpu` and `containerEnv` in `.devcontainer/devcontainer.json`. The override only bypasses the import check; it's safe here because our Sparsh force path does not dispatch to the xformers flash backend. If you ever route Sparsh attention through that backend, re-verify or downgrade flash_attn to 2.7.4.

**`TORCH_CUDA_ARCH_LIST` must cover the GPU you actually run on — a mismatch fails silently, not loudly** — the image sets this once (`Dockerfile.ontouch.gpu`, also mirrored in `containerEnv`) and *every* CUDA extension inherits it: the ones built during the image build (pytorch3d, kaolin, nvdiffrast, SAM2's `_C`) and the ones JIT-built at first use (gsplat). Only the JIT ones can be fixed by clearing a cache; the baked-in ones need a rebuild of that package (or the image). Cubins are forward-compatible across *minor* revisions only — `sm_X.y` runs on `sm_X.z` for `z ≥ y`, never backwards — which is why an `sm_89` build fails on `sm_86` while the `sm_80` wheels (xformers, flash-attn) are fine on both. Audit the whole venv with `cuobjdump --list-elf` over `site-packages/**/*.so`. Only the listed archs get cubins and **no PTX fallback is emitted**, so on an unlisted GPU every kernel launch fails with `no kernel image is available for execution on the device`. Libraries that check launch errors surface that message; libraries that don't read uninitialized device memory and carry on. gsplat is the latter — its packed projection reads `nnz` back from the device and allocates a tensor of that size, so a wrong arch shows up as `RuntimeError: Trying to create tensor with negative dimension -1080311984` from `projection_ewa_3dgs_packed_fwd`, with the number changing every run. That tell — *a garbage value that differs run to run* — means "kernels aren't running", not "a size was computed wrong". It was originally pinned to `8.9` (Ada) while the dev machine is an RTX A6000 (`sm_86`); now `8.6;8.9`. Keep it a superset of every GPU the image runs on. Diagnose with `torch.cuda.get_device_capability()` vs. `grep -o 'gencode[^ ]*' ~/.cache/torch_extensions/py312_cu126/<ext>/build.ninja`, or `cuobjdump --list-elf <ext>.so`. Changing the value invalidates the JIT cache, so those extensions rebuild on next use (~3 min for gsplat) — the baked-in ones need an image rebuild.

**`sam3d_objects` is patched at build time for a moge unpacking bug** — `sam3d_objects/pipeline/utils/pointmap.py` unpacks `recover_focal_shift` as `shift, focal`, citing [MoGe issue #110](https://github.com/microsoft/MoGe/issues/110). That flipped-output bug is real but lives in moge's **numpy** `solve_optimal_focal_shift`; the **torch** `recover_focal_shift` actually imported there already compensates and returns `(focal, shift)`. The swap therefore installs the depth shift as the focal length — negative and ~13× too small — which silently wrecks layout post-optimization (renders at a mirrored, far-too-wide FOV; IoU pins at 0.000 and the result is still *accepted*). `Dockerfile.ontouch.gpu` fixes it with a `sed` + `grep -q` guard after the clone; the guard fails the build loudly rather than no-op'ing, and stays correct if upstream ever fixes it themselves. Only reachable when a pointmap is supplied from outside (our RGBD path) — upstream's built-in depth model returns intrinsics directly and skips this branch, which is why it survived upstream. The clone is SHA-pinned so the patch can't drift.

**networkx 2.2 is incompatible with Python 3.12 — bumped to 3.x** — `requirements_gpu.txt` had `networkx==2.2` pinned (for the older simulation stack). networkx 2.2 (2018) does `from collections import Mapping, Set, Iterable` in `networkx/classes/graph.py`/`coreviews.py`/`reportviews.py` — files loaded during `networkx/__init__.py`'s own init. Those names were removed from `collections` in Python 3.10 (moved to `collections.abc`), and this image runs Python 3.12, so importing `networkx` 2.2 fails partway through its own package bootstrap. Whatever imports networkx first afterward hits Python's `ImportError: cannot import name 'X' from partially initialized module 'networkx' (most likely due to a circular import)` — surfaced here via kaolin's `ops` subpackage while running SAM3D. It's a Python-version incompatibility, not a true circular dependency, but Python's error text names it a circular import. Fixed live in the container with `pip install -U "networkx>=3.0"` (landing on `3.6.1`); `requirements_gpu.txt` now pins `networkx==3.6.1` to match. That pin is enough to survive a from-scratch rebuild — `Dockerfile.ontouch.gpu` installs `requirements_gpu.txt` wholesale, so it needs no separate `networkx` line of its own.

**SSH agent forwarding into the container shows "The agent has no identities"** — the container's `SSH_AUTH_SOCK` (e.g. `/tmp/vscode-ssh-auth-*.sock`) is a live relay to *whatever `SSH_AUTH_SOCK` the VS Code Server process on the host had at startup* — not necessarily the agent in your current terminal. On a host with multiple ssh-agents (e.g. a persistent one at `/run/user/<uid>/openssh_agent` vs. a per-session forwarded one at `/tmp/ssh-*/agent.<pid>`), `ssh-add`-ing a key in your terminal can load it into the wrong agent. Diagnose by finding the VS Code Server process on the host and reading its actual env:
```bash
pgrep -af vscode-server | head -5
tr '\0' '\n' < /proc/<PID>/environ | grep SSH_AUTH_SOCK
```
Then load the key into *that* socket explicitly, not whatever your shell's `$SSH_AUTH_SOCK` currently points to:
```bash
SSH_AUTH_SOCK=/run/user/<uid>/openssh_agent ssh-add ~/.ssh/id_ed25519
```
No container/window restart needed — the relay is live, so `ssh-add -l` inside the container should immediately reflect it.

`.dockerignore` excludes caches, virtual envs, data directories, model weights, and recordings — mounted at runtime or fetched separately, not baked into the image.

---

## Tests

Mirror the module structure under `tests/`:

```
tests/test_core/                        test_transforms.py, test_pointcloud.py, test_geometry.py, test_frame_stream.py
tests/test_touch/                     test_preprocessing_optical.py, test_preprocessing_magnetic.py
tests/test_config/                      ComponentRegistry tests
tests/test_pipeline/                    Pipeline + Stage tests
tests/test_perception/                  Perception ABC implementation tests
tests/test_collection/                  test_extract_streaming.py — extractor's streaming export paths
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
- **Remote DIGIT via ZMQ** — `RemoteDigitSensor` (`digit_zmq_client.py`) is a drop-in replacement for `DigitSensor` for deployments where the sensor is on a different machine. The server (`digit_zmq_server.py`) runs on the USB-connected host and publishes frames over ZMQ PUB; the client subscribes with ZMQ SUB. Control (ping, get_serial, set_intensity) uses a ZMQ REQ/REP pair on `port+1`. Both satisfy `TactileSensorInterface`. Registry key: `sensor.digit.remote`.
- **Remote DIGIT uses ZMQ PUB/SUB with CONFLATE=1** — the server's stream thread captures frames and publishes multipart messages `[b"digit", seq_u32_BE, jpeg_bytes]` directly; no polling, no backpressure mechanism needed. The client SUB socket sets `CONFLATE=1` so only the freshest frame is kept in the receive buffer — a slow consumer always gets the latest frame, never a stale backlog. The background sub thread calls `poll(timeout=200)` then `recv_multipart()`, decodes JPEG into the frame cache, and exits when `_running` clears. `get_frame()` reads the cache — latency is the JPEG encode + network transit, not a round trip. Multiple clients can subscribe simultaneously at no extra server cost.
- **The DIGIT contact-contrast filter is shared between the dataset viewer and the live sensors** — `ContactContrast` (`touch/preprocessing/optical/contact_contrast.py`, registry key `prep.contact`) holds what used to be an inline block in `visualization/scripts/visualize_depth_to_touch_dataset.py`: signed background difference → BT.601 luma → mid-grey encode (0 change = 127) → CLAHE(24.0, 4×4) → min-max stretch → gamma 0.5 LUT. The difference is kept **signed** on purpose — indentation and release push opposite ways and `cv2.absdiff` throws that away — and the gel's no-contact image is not flat (LED gradient + standing deformation), so the stretch is what makes a few counts of contact visible. It is a `PreprocessingInterface`, so it can be injected into any `TactileSensorInterface`, but the per-frame min-max stretch makes output brightness **incomparable across frames** and stretches a no-contact frame into noise just as hard as a pressed one: it is a display filter, not a contact metric (that is `digit_contact_scores`). `touch/real/scripts/digit_contact_contrast_viewer.py` runs it live on USB or ZMQ sensors and `visualization/scripts/visualize_digit_contact_contrast.py` runs it over recorded frames on disk (a recording dir, a root to walk, or any folder of images) with window stepping, PNG/mp4 export, and an optional `--contact` overlay/filter driven by `digit_contact_scores_cached`; both draw the same row through `visualization/contact_contrast_panel.py`, which is why that module stays pure cv2/numpy — a script under `touch/` imports it, so it must not pull a layer back in. The extraction is bit-exact against the original inline code, pinned by `tests/test_touch/test_preprocessing_optical.py::TestContactContrast::test_matches_dataset_viewer_pipeline`.
- **Sparsh force estimation** — `SparshForceEstimator` (`force_estimator.py`) wraps the Sparsh ForceFieldModule; `SparshForceController` (`digit_force_estimation.py`) runs multi-sensor PD control on top of it. These are separate classes — load the estimator once, pass it to the controller.
- **FoundationPose is the preferred offline 6D tracker** (`recon.foundationpose`) — `FoundationPoseEstimator` (`perception/threed/foundationpose_pose_estimator.py`) wraps NVIDIA FoundationPose (installed at `/opt/ontouch/src/FoundationPose` via a `.pth` file; weights bind-mounted read-only at `/opt/foundationpose_weights` and symlinked to `<repo>/weights` **at image build time** — FoundationPose hardcodes that path, and a hand-made symlink lives in the container's writable layer, so it vanishes on container recreation and resurfaces much later as `FileNotFoundError: weights/2024-01-11-20-02-45/config.yml`). Hybrid lifecycle: `register()` from a SAM mask, `track_one()` per frame, re-register when the frame-local quality gate trips (depth-residual `fitness`/`icp_rmse` + rendered-mask `mask_iou`; no temporal-smoothness gate — the robot moves abruptly). The offline batch script (`threed_foundationpose_track_object_offline.py` + `cfg/foundationpose_track_recordings.yaml`) writes the same NPZ/`threed_object.npy` contract as the ICP script, backing up an existing `threed_object.npy` to `threed_object_icp_backup.npy` first. The old ICP script remains for comparison; shared loaders live in `perception/threed/recording_io.py`.
- **The offline ICP tracker constrains its rotation deltas once the gels report contact** — a grasped object can only move as the hand moves it (a few degrees per frame at 30 Hz), so from first contact onward `threed_icp_track_object_offline.py` rejects any alignment further than `rotation_constraint.max_delta_deg` from the previous *saved* pose's rotation. The gate is applied at **candidate selection**, not inside ICP: every FPFH restart plus the warm-starts is kept, the admissible ones are filtered, and the best-fitness admissible one wins — so a frame that has a good, legal fit is unaffected. Only when nothing is admissible is the winner projected back onto the budget (`clamp_rotation`, a geodesic step via `cv2.Rodrigues`) and ICP re-run from there; if it escapes again the projection is kept and re-scored with `evaluate_registration` in the same direction ICP ran, so a clamped frame's fitness/rmse stay comparable to every other frame's — downstream gates on them. The reference is the last saved rotation, **not** the last one that cleared `warm_start_min_fitness`: it is the saved chain that must stay continuous, and a stale reference would be measured against a hand that kept moving. Skipped frames widen the budget proportionally (`scale_with_frame_gap`), but only up to `max_gap_frames`: past that the frame is tracked **unconstrained** rather than under a stretched budget, because a 170-frame gap scales to 850° and any cap low enough to reject a bad fit also rejects a good one — there is no continuity left to enforce, so the chain re-anchors on that frame's result. Per-frame trace (`grasped`, `rot_delta_deg`, `rot_clamped`) rides through the NPZ into the `threed_object.npy` extras, since the NPZ is deleted at the end of the run — the unconstrained pre-grasp deltas printed per run are the baseline the budget should be sized against. Grasp detection is the DIGIT detector from `touch/dataset/d2t_dataset.py` (`digit_contact_scores_cached` + `combine_contact_sides` + `first_contact_index`, now shared with the extrinsics calibration and keyed on the same on-disk score cache, so all three agree on which frame the grasp starts and only the first to run pays for the decode). `require: both` is load-bearing for the same reason it is there. The `touch` import is **deferred inside `load_grasp_flags`** — `perception/` sits below `touch/`, so a module-scope import would reverse the dependency for everyone importing `perception`; the script is an application and pays it only when the constraint is enabled.
- **The grasped-phase anchor can be set by hand through CloudCompare** (`manual_reference` in `icp_track_recordings.yaml`, `perception/threed/manual_alignment.py`) — the rotation constraint keeps the pose chain continuous but inherits whatever rotation ICP held at first contact, and on strawberry_11 that inheritance is worthless: unconstrained frame-to-frame rotation there runs at a **97° median** (511 pre-grasp poses, 510 of them consecutive frames; still 72.7° median when restricted to fitness > 0.7). With the anchor enabled the tracker stops at the first grasped frame, writes `cad.ply` (scale-corrected, centred, coloured) + `obs.ply` (the observation *after* every filter — a different pair would align the wrong thing) under `threed_object/manual_ref/<camera>/`, opens CloudCompare on them, and waits. You rotate, save as `cad_aligned.ply`, close the window. **The rotation is recovered by index correspondence, not read out of the tool** — PLY preserves vertex order, so vertex *i* matches vertex *i* and the fit is closed-form Kabsch with the correspondences already known; any tool that rotates a cloud and saves a PLY works identically, and nothing depends on CloudCompare's console output. Translation is discarded on purpose (both clouds are centred, position comes from the observation centroid, and CloudCompare may apply a global shift on load). Every non-rigid way the round trip can come back is rejected rather than absorbed: changed point count, `det < 0` (the usual Kabsch reflection fix would return a plausible *wrong* rotation), a size change, or a per-point residual above 0.1 mm. The anchor frame is then pinned by handing `run_icp` the manual rotation with a **zero** budget, so the existing projection path scores it honestly and `mode_used` records `manual_anchor`; the result is cached in `manual_reference_pose.json` keyed on camera **and mesh path**, so only the first run is interactive and a regenerated mesh invalidates it. When the binary is absent (the normal case in the container) the run waits for the file instead, so the alignment can be done on another machine over the shared drive.
- **Never `np.load` a per-frame array whole — stream it with `core/frame_stream.py`** — `save_recordings()` boxes per-frame keys as `dtype=object` to tolerate a `None` frame, and `np.array(frames, dtype=object)` then broadcasts all the way down to *per-pixel* Python objects: `orbbec_depth_data` is a 15 GB pickle of ~1.7e9 individual Python floats, and `np.load(allow_pickle=True)` needs tens of GB of PyObjects to rebuild it (the OOM kill that used to take out `retrieve_closest_frame_with_highest_n_per_camera.py`, and later the extractor itself). `frame_stream` walks the pickle's opcode stream instead — the elements are fixed-width, self-delimiting opcodes (`BINFLOAT`/`BININT1`/`BININT2`) in batches of 1000, so runs of one opcode decode vectorized — and yields one frame at a time (15 GB in ~80 s at 1.2 GB peak, I/O bound). Two entry points: `open_frame_reader(path)` for a file on disk (remembers each frame's byte offset as it goes, so re-reading a chosen frame after a pass seeks straight to it) and `open_pickled_frame_stream(stream, shape)` for a forward-only stream that can't seek cheaply — a `.npz` member mid-inflate — which is single-pass and has no `frame()`. Plain-dtype `.npy` files take the mmap path instead. It lives in `core/` because it's pure numpy/stdlib and the extractor imports it; under `perception/threed/` the package `__init__` would drag open3d + warp/CUDA (~7.5 s) into every extraction run.
- **Both extractor export paths stream; object-dtype keys are transcoded to plain dtype on the way out** — `StreamingArrayExporter` slices plain-dtype frames off the decompressed byte stream by offset, and hands object-dtype keys to `open_pickled_frame_stream`. Measured on 240×480×640 boxed uint16: peak RSS 0.21 GB and *flat* in frame count, vs. 3.5 GB and linear for the old one-shot `collection_set[key]` decompress. The pickled path writes a **plain** array — `uint8` for keys exported as PNGs, `float32` for raw ones (what `open_frame_reader` already returned for these files, so downstream values don't move) — which makes freshly extracted recordings mmap-able and roughly halves them on disk vs. the ~9-bytes-per-element pickle. Recordings extracted before this change still have the object layout; `open_frame_reader` handles both, so there's no need to re-extract. Keys whose object elements aren't scalars (a per-frame dict) raise `UnsupportedFrameLayout` before writing anything and fall back to the full load with a warning.
- **The same per-pixel boxing bites on the read side of masks** — rebuilding `{cam: (N,H,W)}` with `np.array(frames, dtype=object)` re-boxes 1.7 GB of uint8 masks into 13 GB of PyObjects; fill a preallocated `np.empty(N, dtype=object)` instead. It only shows up on cameras that never dropped a frame; one `None` makes the list ragged and silently dodges the broadcast.
- **SAM3D meshes are NOT metric** despite the "scale baked into vertices" convention — e.g. strawberry_0's mesh needed ×1.77–1.82 correction (this is what the ICP tracker's PCA-scale step silently compensated). The FoundationPose script estimates an isotropic scale once per recording (robust PCA extent of the masked depth cloud vs. mesh extent, ref camera `scale_ref_camera`), hands FP the **centred, scale-corrected** mesh, and emits `pca_scale_matrix = s·I`, `mesh_scale_scalar = 1.0` — downstream `_make_scaled_mesh_obj` reconstructs exactly the mesh FP used, and the SVD orthonormalization in `load_threed_object_poses` is a no-op on FP's already-rigid rotations. Part of that under-scaling was bugs, not model error: with the gsplat arch, moge unpack, and camera-convention fixes in place, apple_4 goes 3.9 cm → 4.4 cm (measured ≈7 cm), i.e. the correction factor drops from ~×1.8 to ~×1.6. Meshes generated before those fixes are systematically the *most* undersized.

- **SAM3D's pointmap and pose are in the PyTorch3D camera frame, not OpenCV** — `InferencePipelinePointMap.compute_pointmap` applies its OpenCV→PyTorch3D conversion (a 180° rotation about the optical axis, `diag(-1,-1,1)`) only to pointmaps produced by its own depth model; a pointmap passed in from outside is assumed to already be in the PyTorch3D frame (+x left, +y up), and everything returned — quaternion and translation — is in that frame too. `SAM3DPoseEstimator` converts in both directions (`_CV_P3D_FLIP`); the matrix is its own inverse, and left-multiplies the pose only, since the canonical object frame is unaffected. The returned quaternion is also **scalar-first** `(w,x,y,z)` (pytorch3d's `matrix_to_quaternion`), so it needs a roll before `scipy.spatial.transform.Rotation.from_quat`, which reads scalar-last. Feeding an OpenCV pointmap instead makes SAM3D's own intrinsics inference return a *negative* focal length — the fastest way to spot this regressing.

- **SAM3D's layout post-optimization improves silhouette IoU but degrades metric depth** — Step 3 (render-and-compare) maximizes mask IoU only, and silhouette IoU is degenerate along the scale-vs-depth ray, so it freely trades one for the other. Measured on apple_4 by posing the mesh and comparing against the back-projected masked depth cloud (centroid distance + depth→mesh nearest-neighbour): **6.5 mm with post-optimization off, 143 mm with it on** — the mesh ends up displaced by twice the object's own diameter. It moved a correct `t_z = 0.459 m` (observed surface depth 0.465 m) to 0.322 m while inflating scale 0.044 → 0.051, and IoU rose 0.50 → 0.85 the whole time. Injecting the true intrinsics raises the starting IoU but does not fix the drift — it's the objective, not the calibration. Since our RGBD path already supplies metric depth, prefer the pre-optimization pose: pass `with_layout_postprocess=False`, or `Enable_rendering_optimization=False` to keep Steps 1–2.
- **Corrected extrinsics are substituted at pose-load time, never by re-tracking** — `load_threed_object_poses(..., extrinsics_override={cam_key: E_new})` (`depth_patch/camera_3d_pose_renderer_utils.py`) **rebuilds** the robot-frame pose as `E_new @ pose_matrix` and discards the stored `T_robot_from_cad`. That stored matrix is `E_old @ T_cam_from_cad`, frozen when the tracker ran; `pose_matrix` is the camera-frame pose every `ObjectPoseInterface` must return, and *that* part was never wrong — only the hand-eye that mapped it out. So `E_old` is never consulted and nothing is inverted: the override is absolute, not a delta, and cannot drift with how wrong the old calibration was. Config key `pose.extrinsics_override: {cam_key: path}` on both `render_d2t_contact_depth_patches.yaml` and `calibrate_extrinsics_from_first_contact.yaml`, resolved by `load_extrinsics_override` (raises on a missing file — falling back silently would render a whole dataset against the calibration the caller just declared wrong). Overridden poses carry `extrinsics_overridden: True` in their meta and the loader logs the displacement per camera. Legacy payload shapes hold the camera-frame pose already, so there the override just stands in for `camera_to_world`. **Closed loop on the strawberries**: substituting the first-contact result moves every pose by exactly 42.2 mm (‖Δt‖) and drops the lateral residual 43.3 → 10.3 mm — identical to the fit's in-sample prediction — with the closing-axis offset going +40.0 → +3.9 mm, i.e. the object ends up centred between the gels. Axial residual is unchanged at 38.0 mm by construction. One trap this exposed: anything decomposing residuals along the viewing ray must take the camera origin from the *same* `E` that produced the poses (`_camera_origins` prefers the override) — a 42 mm correction at 120 mm range swings the ray ~20°, enough to make a before/after lateral-vs-axial comparison meaningless. **Re-rendered** all eight pose-carrying strawberry recordings (1458 frames) through it; on `strawberry_11`'s 44 both-gel contact frames the left patch went from a surface at **436 mm** (the background — the model was being trained to map far scene geometry to tactile images) to **12.5 mm** at the gel, valid-pixel coverage 21.3% → 59.4%; right 66 mm → 27 mm, 13.9% → 57.1%. The fraction of *all* rendered frames that are empty barely moves (41.4% → 40.8%) because those are frames where the gripper simply is not near the object — `drop_empty_depth` removes them and they were never the problem.

- **The camera→robot extrinsics are fine-tuned against first contact, and only across the viewing ray** — `touch/dataset/scripts/calibrate_extrinsics_from_first_contact.py` (+ `cfg/calibrate_extrinsics_from_first_contact.yaml`) uses the DIGIT contact detector as a geometric constraint: at first contact the object centre must sit at the gripper centre, so `T_robot_from_cad` (which the tracker writes as `E · T_cam_from_cad`) must equal the midpoint of the two DIGIT cameras under MuJoCo FK, and a left-multiplied correction on that point *is* a correction of `E`. Measured on 6 strawberry recordings (172 frames): the object sat **57.6 mm rms** from the gripper centre, i.e. well outside the gel gap. That error splits cleanly, and the split is the whole point — **across** the camera's viewing rays it is a consistent 43 mm that a 3-DoF translation removes down to **10.9 mm leave-one-instance-out**; **along** the rays it is 38 mm rms with a mean of only −12 mm, i.e. scatter, not bias. The lateral part is extrinsics (the tracker is pinned sideways by the mask — reprojecting a pose lands within ~10–40 px of the mask centroid); the axial part is the tracker fitting a mesh whose scale is itself estimated from the same occluded depth, and must not be averaged into the correction — hence `fit.model: translation_lateral` (pinv with a relative eigenvalue cutoff drops the near-singular along-ray direction) rather than plain `translation`. `rigid` is fitted and reported too, and is visibly degenerate here (178° rotation, 730 mm translation, LOO lateral *worse* at 17.6 mm) because the contact points span only 29×12×6 mm. Δt ≈ (−37, +11, +17) mm for `rs_D405`, stable to ±3 mm over contact thresholds 0.012–0.019 (0.017 — the `D2TDataset` default — gives the most usable recordings and the lowest LOO; below 0.012 the detector fires before the grasp closes and the fit degrades; at 0.021 no recording registers contact at all). **`contact.require: both` is load-bearing, not a formality** — the right gel triggers 60-364 frames before the left in all six recordings, and its *median* contact score exceeds 0.017 in 6 of 10 (a baseline offset, not touch: suspect its `bg_frame`/standing deformation). Under `either` every anchor would be that early one-sided trigger, with the object not yet between the gels. Both the anchor frame and every aggregated frame are gated on `left & right`, and the `first` mode's pose search runs forward only — a pose from before first contact would buy a sample at the cost of the premise. `D2TDataset` is protected by the same rule via its `require_both_contact=True` default; per-side use of that dataset is not. Sanity floor: MuJoCo's DIGIT midpoint agrees with the robot's own reported `O_T_EE` to **2.6 mm** across every recording, so the kinematics is not what is wrong.

- **Robot RPC client is endpoint-configurable** — `FrankaRPCClient` (`hardware/robot/franka_rpc_client.py`) resolves its URL as: explicit `server_url` arg > `ONTOUCH_ROBOT_URL` env var > `DEFAULT_ROBOT_URL` (`http://10.42.0.175:9000/RPC2`). Set `ONTOUCH_ROBOT_URL` to re-point the client (e.g. from inside the dev container) without editing code. The server (`scripts/franka_rpc_server.py`, runs on the FCI host, imports `pylibfranka`) binds `0.0.0.0` — for cross-machine/container access its container must **publish** the port (`docker run -p 9000:9000` or `--network=host`); a `0.0.0.0` bind alone is invisible outside the robot container. From the dev container, egress to the robot LAN works via bridge NAT (a closed port shows as a connect timeout, not "network unreachable"). Note: the per-script hardcoded URLs in `hardware/robot/scripts/` predate the env var and still override it.

---

## What's still in progress (as of May 2026)

- `collection/` and `evaluation/` scripts are still monolithic — natural next step is deeper Pipeline refactor.
- `touch/virtual/physics/` — TACTO-MuJoCo simulation placeholder, not yet implemented.
- Additional D2T architectures beyond UNet — `ARCH_REGISTRY` is wired; adding a new arch requires registering in `models/__init__.py` and implementing `D2TModel`.
