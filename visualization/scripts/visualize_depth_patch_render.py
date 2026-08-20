"""
Live depth-patch render — MJPEG stream over HTTP.

No X11/display needed. View in your local browser:
    http://localhost:5000

VS Code Dev Containers forward the port automatically.
For plain SSH: ssh -L 5000:localhost:5000 user@host, then open localhost:5000.

Which recording to show comes from visualization/cfg/data_visualizer.yaml (key:
base). Everything that affects the render itself — MuJoCo scene, gripper limits,
sim steps, pose keys and the ICP quality gates — is read from the dataset
renderer's own config (touch/dataset/cfg/render_d2t_contact_depth_patches.yaml,
override with RENDER_D2T_CFG) so this viewer shows exactly the frames that
render_d2t_contact_depth_patches.py writes to contact_depth_patches/.
"""
from __future__ import annotations
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import cv2
import mujoco as mj
from http.server import HTTPServer, BaseHTTPRequestHandler
from omegaconf import OmegaConf

from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer
from touch.virtual.model_based.vision2touch.depth_patch.math_renderer_utils import maybe_deg2rad
from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import ensure_Tx7
from touch.virtual.model_based.vision2touch.depth_patch.gripper_renderer_utils import load_gripper_width_series
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import (
    DEFAULT_DEPTH_INLIER_THRESH_M, DEFAULT_MIN_MASK_IOU, SCORE_TRUNCATED,
    best_pose_by_rmse, first_pose_scale, load_threed_object_poses, reject_high_rmse_poses,
)
from touch.virtual.model_based.vision2touch.depth_patch.object_renderer_utils import (
    find_source_mesh, make_scaled_mesh_obj,
)
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import (
    load_cam_to_robot, load_depth_inlier_thresh, load_extrinsics_override,
)

RENDER_CFG_PATH = os.environ.get(
    "RENDER_D2T_CFG",
    str(Path(__file__).resolve().parents[2] / "touch/dataset/cfg/render_d2t_contact_depth_patches.yaml"),
)
PORT = 5000
FPS  = 10

# Match the renderer's logging so the shared helpers report the mesh key, the
# pca scale and how many poses the RMSE gate rejected.
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

_lock        = threading.Lock()
_jpeg_frame  = b""
_frame_count = 0


def set_frame(bgr: np.ndarray) -> None:
    global _jpeg_frame, _frame_count
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        with _lock:
            _jpeg_frame  = buf.tobytes()
            _frame_count += 1


class MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"""
<html><body style="background:#111;margin:0">
<img id="f" src="/stream" style="max-width:100%;display:block;margin:auto">
</body></html>""")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                last = 0
                while True:
                    with _lock:
                        cnt = _frame_count
                        jpg = _jpeg_frame
                    if cnt != last and jpg:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
                        last = cnt
                    else:
                        time.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_response(404)
            self.end_headers()


def render_overview(overview_rend, data):
    overview_rend.update_scene(data, camera="orbbec")
    return cv2.cvtColor(overview_rend.render(), cv2.COLOR_RGB2BGR)


def build_panel(render_out, cam_names, overview_bgr, frame_idx, rec_idx, fitness):
    ov_label = np.full((18, overview_bgr.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(ov_label,
                f"overview  patch {frame_idx:06d}  rec_frame {rec_idx}  fitness={fitness:.3f}",
                (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 180), 1)
    rows = [ov_label, overview_bgr]

    cam_w = overview_bgr.shape[1] // 2
    cam_h = max(overview_bgr.shape[0] // max(len(cam_names), 1), 1)
    for cam in cam_names:
        rgb_bgr = cv2.resize(cv2.cvtColor(render_out.rgb[cam], cv2.COLOR_RGB2BGR), (cam_w, cam_h))
        d_norm  = cv2.normalize(
            render_out.depth_mm[cam].astype(np.float32), None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        d_color = cv2.resize(cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO), (cam_w, cam_h))
        row = np.hstack([rgb_bgr, d_color])
        banner = np.full((18, row.shape[1], 3), 40, dtype=np.uint8)
        cv2.putText(banner, cam, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        rows += [banner, row]
    return np.vstack(rows)


def main():
    config_path = Path(__file__).parent.parent / "cfg" / "data_visualizer.yaml"
    args = OmegaConf.load(config_path)
    cfg = OmegaConf.load(RENDER_CFG_PATH)
    print(f"[viz] render settings from {RENDER_CFG_PATH}")

    pose_keys = list(cfg.pose["keys"])

    # base may be the extracted recording dir itself or an instance dir
    # containing one (the other viz scripts take the instance dir).
    recording_dir = args.base
    if not os.path.isdir(os.path.join(recording_dir, cfg.data_layout.threed_object_dir)):
        candidates = sorted(
            d for d in Path(recording_dir).iterdir()
            if d.is_dir() and d.name.startswith(cfg.data.extracted_prefix)
        )
        if candidates:
            recording_dir = str(candidates[-1])
            print(f"[viz] base is an instance dir; using recording {recording_dir}")

    threed_dir  = os.path.join(recording_dir, cfg.data_layout.threed_object_dir)
    npy_path    = os.path.join(threed_dir, "threed_object.npy")
    traj_path   = os.path.join(recording_dir, cfg.data_layout.traj)
    widths_path = os.path.join(recording_dir, cfg.data_layout.gripper_widths)

    mesh_src = find_source_mesh(threed_dir, pose_keys)
    if mesh_src is None:
        raise SystemExit(f"No mesh.ply under {threed_dir} for any of {pose_keys}")

    cam_to_robot = None
    cam_to_robot_path = cfg.data_layout.cam_to_robot
    if cam_to_robot_path and os.path.isfile(str(cam_to_robot_path)):
        cam_to_robot = load_cam_to_robot(str(cam_to_robot_path))
        print(f"[viz] loaded cam-to-robot transform from {cam_to_robot_path}")

    poses_by_key, n_frames = load_threed_object_poses(
        npy_path, pose_keys, camera_to_world=cam_to_robot,
        extrinsics_override=load_extrinsics_override(cfg.pose.get("extrinsics_override", None)),
    )
    if n_frames <= 0:
        raise SystemExit(
            f"No poses in {npy_path} for keys {pose_keys}. A 128-byte file here is the empty "
            f"placeholder written before tracking: the mesh exists but the offline tracker has "
            f"not been run for this recording. Run "
            f"perception/threed/scripts/threed_foundationpose_track_object_offline.py on it first."
        )
    # Same scoring mode the renderer uses, read from the same key — otherwise the
    # viewer's gate keeps a different set of frames than the ones on disk.
    score_mode = str(cfg.pose.get("score", SCORE_TRUNCATED))
    if score_mode == SCORE_TRUNCATED:
        depth_inlier_thresh_m = load_depth_inlier_thresh(
            threed_dir,
            default=float(cfg.pose.get("depth_inlier_thresh_m", DEFAULT_DEPTH_INLIER_THRESH_M)),
        )
    else:
        depth_inlier_thresh_m = DEFAULT_DEPTH_INLIER_THRESH_M
    reject_high_rmse_poses(
        poses_by_key, cfg.pose.get("rmse_reject_percentile", None),
        depth_inlier_thresh_m,
        max_pose_score_m=cfg.pose.get("max_pose_score_m",
                                      cfg.pose.get("max_rmse_trunc_m", None)),
        score=score_mode,
    )

    min_fitness  = float(cfg.pose.min_fitness)
    min_mask_iou = float(cfg.pose.get("min_mask_iou", DEFAULT_MIN_MASK_IOU))
    # Count survivors up front. If every pose is gated out the render loop below
    # publishes no frame and prints nothing, which is indistinguishable from a
    # hang — so fail here instead, while the reason is still on screen.
    n_pass = sum(
        best_pose_by_rmse(
            poses_by_key, pose_keys, t, min_fitness=min_fitness,
            min_mask_iou=min_mask_iou, depth_inlier_thresh_m=depth_inlier_thresh_m,
            score=score_mode,
        )[1] is not None
        for t in range(n_frames)
    )
    print(f"[viz] {n_pass}/{n_frames} poses pass the quality gates")
    if n_pass == 0:
        raise SystemExit(
            f"Every pose was rejected (min_fitness={min_fitness}, min_mask_iou={min_mask_iou}, "
            f"rmse_reject_percentile={cfg.pose.get('rmse_reject_percentile', None)}, "
            f"max_pose_score_m={cfg.pose.get('max_pose_score_m', None)}) — nothing to render. "
            f"Loosen the gates in {RENDER_CFG_PATH}."
        )

    pca_scale, mesh_scale = first_pose_scale(poses_by_key, pose_keys)

    tmp = tempfile.NamedTemporaryFile(mode="wb", dir="/tmp", suffix="_scaled.obj", delete=False)
    tmp.close()
    scaled_mesh = make_scaled_mesh_obj(mesh_src, pca_scale, mesh_scale, tmp.name)

    renderer = DepthPatchRenderer(
        scene_xml_path=cfg.simulation.xml,
        render_width=cfg.simulation.render_w,
        render_height=cfg.simulation.render_h,
        gripper_min_width_m=cfg.simulation.gripper_min_m,
        gripper_max_width_m=cfg.simulation.gripper_max_m,
        gripper_default_cmd=cfg.simulation.gripper_default,
        object_mesh_path=scaled_mesh,
        object_scale_path=None,
        object_body_name=cfg.simulation.object_body,
    )
    overview_rend = mj.Renderer(renderer.model, width=480, height=360)
    joint_traj    = maybe_deg2rad(ensure_Tx7(np.load(traj_path)))
    widths        = load_gripper_width_series(widths_path)
    n_traj        = joint_traj.shape[0]
    cam_names     = renderer.get_camera_names()

    server = HTTPServer(("0.0.0.0", PORT), MJPEGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Serving at http://localhost:{PORT}")
    print(f"Rendering {n_traj} frames | cameras: {cam_names}")

    print(f"[viz] pose score mode: {score_mode} (tau={depth_inlier_thresh_m:.4f} m)")

    n_sim_steps = int(cfg.simulation.n_sim_steps)
    save_every  = int(cfg.output.save_every)

    frame_dt = 1.0 / FPS
    try:
        while True:
            # frame_idx counts rendered frames only — same counter the renderer
            # uses to name cam_*_%06d.png, so the label identifies the patch on disk.
            frame_idx = 0
            for traj_idx in range(n_traj):
                t0 = time.time()
                rec_idx = traj_idx % n_frames

                _, pos, quat, fitness, _ = best_pose_by_rmse(
                    poses_by_key, pose_keys, rec_idx, min_fitness=min_fitness,
                    min_mask_iou=min_mask_iou,
                    depth_inlier_thresh_m=depth_inlier_thresh_m,
                    score=score_mode,
                )
                if pos is None:
                    continue

                out = renderer.render_frame(
                    object_pose=(pos, quat),
                    robot_qpos=joint_traj[traj_idx],
                    gripper_width=float(widths[traj_idx % len(widths)]),
                    n_sim_steps=n_sim_steps,
                )
                saved = frame_idx % save_every == 0
                frame_idx += 1
                if not saved:
                    continue

                overview = render_overview(overview_rend, renderer.data)
                set_frame(build_panel(out, cam_names, overview, frame_idx - 1, rec_idx, fitness))

                sleep = frame_dt - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)

    except KeyboardInterrupt:
        pass

    server.shutdown()
    del overview_rend
    renderer.close()
    try:
        os.unlink(tmp.name)
    except OSError:
        pass


if __name__ == "__main__":
    main()
