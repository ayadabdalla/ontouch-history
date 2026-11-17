# OnTouch

**OnTouch** is a research framework for robotic manipulation built around touch. Cameras and 3D perception support the tactile experiments, and each part can also be used on its own.

<p align="center">
  <img src="docs/digit_grasp.gif" width="420" alt="Grasping an egg: target object, RGB view of the robot, and the left and right DIGIT touch images">
  <img src="docs/cup_grasp.gif" width="420" alt="Grasping a patterned cup: target object, RGB view of the robot, and the left and right DIGIT touch images">
  <br><em>Grasping an egg (left) and a patterned cup (right) with two DIGIT touch sensors: target object, RGB view, and left and right DIGIT images.</em>
</p>

<p align="center">
  <img src="docs/mandarin_overlay.png" width="420" alt="A peeled mandarin held between the DIGIT-equipped fingers, with its mask overlaid">
  <img src="docs/strawberry_overlay.png" width="420" alt="A strawberry held between the DIGIT-equipped fingers, with its mask overlaid">
  <br><em>A peeled mandarin (left) and a strawberry (right) between the DIGIT-equipped fingers, with the object mask overlaid.</em>
</p>

> **Unpublished research — all rights reserved.** You are welcome to read this repository, but it is not open source. Publishing any part of it, including the Geometric Force theory, reusing the code, or redistributing it requires the author's written permission. See [LICENSE](LICENSE).

---

## Geometric Force

<p align="center">
  <img src="docs/geometric_force_explainer.gif" width="640" alt="Animated explainer of the Geometric Force">
</p>

---

## What's inside

| Area | Components |
|------|------------|
| Touch sensing | DIGIT sensors, local over USB or remote over ZMQ; optical and magnetic preprocessing; a mock DIGIT |
| Depth to touch | Depth-patch renderer and D2T models that predict touch images from depth |
| Force | Sparsh force estimation and multi-sensor force control |
| Segmentation | SAM 2 (point prompts) and SAM 3 (text prompts) |
| 3D perception | SAM 3D Objects (object reconstruction from a single image), FoundationPose (6D pose tracking), ICP tracking, multi-view reconstruction |
| Feature matching | RoMa and CoTracker |
| Hardware | Orbbec and RealSense RGB-D cameras; Franka arm and gripper over XML-RPC |
| Infrastructure | A pipeline that chains capture, segmentation, pose, and prediction steps, and a registry that builds any component by name |

## Repository layout

```
core/            math primitives: transforms, geometry, point clouds, images
touch/           tactile sensors, preprocessing, depth-to-touch, force
hardware/        device drivers: cameras, robot, gripper
perception/      segmentation, 3D pose and reconstruction, feature matching
pipeline/        Stage and Pipeline engine with concrete stages
collection/      data collection scripts
evaluation/      experiment evaluation scripts
config/          component registry
visualization/   display utilities
tests/           pytest suite mirroring the modules
```

## Getting started

Docker is the supported setup: a GPU image (CUDA 12.6, Ubuntu 24.04, Python 3.12) built from `Dockerfile.ontouch.gpu`. The build fetches private repositories (co-tracker, digit-interface, sparsh, sam-3d-objects) over SSH, so load a GitHub key first:

```bash
git clone --recurse-submodules git@github.com:ayadabdalla/ontouch.git && cd ontouch
eval $(ssh-agent -s) && ssh-add ~/.ssh/id_ed25519
DOCKER_BUILDKIT=1 docker build --ssh default -t ontouch:latest -f Dockerfile.ontouch.gpu .
```

CUDA extensions are compiled for `TORCH_CUDA_ARCH_LIST="8.6;8.9"` (RTX 30xx/40xx); pass `--build-arg TORCH_CUDA_ARCH_LIST=...` for other GPUs.

Then open the repository in VS Code and choose **Reopen in Container**. Edit the `mounts` in `.devcontainer/devcontainer.json` to point at your dataset drives.

## Usage

Components are built by name from the registry:

```python
from config import registry

camera = registry.build("camera.orbbec")
sensor = registry.build("sensor.digit.remote", host="<digit-host>")
segmenter = registry.build("seg.sam3", text_prompt="strawberry")
```

Robot scripts reach the Franka RPC server at `$ONTOUCH_ROBOT_URL` (default `http://localhost:9000/RPC2`).

## Tests

```bash
pytest -m "not hardware and not slow"   # no devices, no model inference
pytest                                  # everything
```

See [docs/troubleshooting.md](docs/troubleshooting.md) for known issues.

## References

- **DIGIT** — Lambeta et al., *DIGIT: A Novel Design for a Low-Cost Compact High-Resolution Tactile Sensor*, IEEE RA-L 2020. [GitHub](https://github.com/facebookresearch/digit-interface)
- **Tacto** — Wang et al., *TACTO: A Fast, Flexible, and Open-source Simulator for High-Resolution Vision-based Tactile Sensors*, arXiv:2012.08495. [GitHub](https://github.com/facebookresearch/tacto)
- **Sparsh** — Higuera et al., *Sparsh: Self-supervised touch representations for vision-based tactile sensing*, arXiv:2410.24090. [GitHub](https://github.com/facebookresearch/sparsh)
- **SAM 2** — Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714. [GitHub](https://github.com/facebookresearch/sam2)
- **SAM 3** — Carion et al., *SAM 3: Segment Anything with Concepts*, arXiv:2511.16719. [GitHub](https://github.com/facebookresearch/sam3)
- **SAM 3D** — SAM 3D Team, *SAM 3D: 3Dfy Anything in Images*, arXiv:2511.16624. [GitHub](https://github.com/facebookresearch/sam-3d-objects)
- **FoundationPose** — Wen et al., *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects*, CVPR 2024, arXiv:2312.08344. [GitHub](https://github.com/NVlabs/FoundationPose)
- **RoMa** — Edstedt et al., *RoMa: Robust Dense Feature Matching*, arXiv:2305.15404. [Project page](https://parskatt.github.io/RoMa/)
- **CoTracker** — Karaev et al., *CoTracker: It is Better to Track Together*, arXiv:2307.07635. [Project page](https://co-tracker.github.io/)

## License

All rights reserved — see [LICENSE](LICENSE).
