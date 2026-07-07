"""
Live depth-patch render — MJPEG stream over HTTP.

No X11/display needed. View in your local browser:
    http://localhost:5000

VS Code Dev Containers forward the port automatically.
For plain SSH: ssh -L 5000:localhost:5000 user@host, then open localhost:5000.

Config is read from visualization/cfg/data_visualizer.yaml.
Relevant keys: base (recording dir), xml_path.
"""
from __future__ import annotations
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import cv2
import open3d as o3d
import mujoco as mj
from http.server import HTTPServer, BaseHTTPRequestHandler
from omegaconf import OmegaConf

from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer
from touch.virtual.model_based.vision2touch.depth_patch.math_renderer_utils import maybe_deg2rad
from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import ensure_Tx7
from touch.virtual.model_based.vision2touch.depth_patch.gripper_renderer_utils import load_gripper_width_series
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import (
    load_threed_object_poses, best_pose_by_rmse,
)

POSE_KEYS   = ["orbbec", "rs_D405", "rs_D435"]
MIN_FITNESS = 0.2
PORT        = 5000
FPS         = 10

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


def make_scaled_mesh(src, pca_scale, mesh_scale, out):
    mesh = o3d.io.read_triangle_mesh(src)
    mesh.scale(mesh_scale, center=[0, 0, 0])
    verts = np.asarray(mesh.vertices)
    verts = (verts - verts.mean(axis=0)) @ pca_scale.T
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out, mesh)
    return out


def render_overview(overview_rend, data):
    overview_rend.update_scene(data, camera="orbbec")
    return cv2.cvtColor(overview_rend.render(), cv2.COLOR_RGB2BGR)


def build_panel(render_out, cam_names, overview_bgr, traj_idx, n_traj, fitness):
    ov_label = np.full((18, overview_bgr.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(ov_label, f"overview  frame {traj_idx}/{n_traj}  fitness={fitness:.3f}",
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

    # base may be the extracted recording dir itself or an instance dir
    # containing one (the other viz scripts take the instance dir).
    recording_dir = args.base
    if not os.path.isdir(os.path.join(recording_dir, "threed_object")):
        candidates = sorted(
            d for d in Path(recording_dir).iterdir()
            if d.is_dir() and d.name.startswith("extracted_recording")
        )
        if candidates:
            recording_dir = str(candidates[-1])
            print(f"[viz] base is an instance dir; using recording {recording_dir}")
    xml_path      = args.xml_path

    threed_dir  = os.path.join(recording_dir, "threed_object")
    mesh_src    = os.path.join(threed_dir, "orbbec", "mesh.ply")
    npy_path    = os.path.join(threed_dir, "threed_object.npy")
    traj_path   = os.path.join(recording_dir, "robot_joint_states", "robot_joint_states.npy")
    widths_path = os.path.join(recording_dir, "gripper_widths")

    poses_by_key, n_frames = load_threed_object_poses(npy_path, POSE_KEYS, camera_to_world=None)

    pca_scale = np.eye(3)
    mesh_scale = 1.0
    for key in POSE_KEYS:
        for p, q, f, meta in poses_by_key.get(key, []):
            if p is not None and "pca_scale_matrix" in meta:
                pca_scale  = np.asarray(meta["pca_scale_matrix"])
                mesh_scale = float(meta.get("mesh_scale_scalar", 1.0))
                break
        else:
            continue
        break

    tmp = tempfile.NamedTemporaryFile(mode="wb", dir="/tmp", suffix="_scaled.obj", delete=False)
    tmp.close()
    scaled_mesh = make_scaled_mesh(mesh_src, pca_scale, mesh_scale, tmp.name)

    renderer      = DepthPatchRenderer(xml_path, object_mesh_path=scaled_mesh, object_body_name="mesh")
    overview_rend = mj.Renderer(renderer.model, width=480, height=360)
    joint_traj    = maybe_deg2rad(ensure_Tx7(np.load(traj_path)))
    widths        = load_gripper_width_series(widths_path)
    n_traj        = joint_traj.shape[0]
    cam_names     = renderer.get_camera_names()

    server = HTTPServer(("0.0.0.0", PORT), MJPEGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Serving at http://localhost:{PORT}")
    print(f"Rendering {n_traj} frames | cameras: {cam_names}")

    frame_dt = 1.0 / FPS
    try:
        while True:
            for traj_idx in range(n_traj):
                t0 = time.time()
                rec_idx = traj_idx % n_frames if n_frames > 0 else 0

                _, pos, quat, fitness, _ = best_pose_by_rmse(
                    poses_by_key, POSE_KEYS, rec_idx, min_fitness=MIN_FITNESS,
                )
                if pos is None:
                    continue

                out = renderer.render_frame(
                    object_pose=(pos, quat),
                    robot_qpos=joint_traj[traj_idx],
                    gripper_width=float(widths[traj_idx % len(widths)]),
                )
                overview = render_overview(overview_rend, renderer.data)
                set_frame(build_panel(out, cam_names, overview, traj_idx, n_traj, fitness))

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
