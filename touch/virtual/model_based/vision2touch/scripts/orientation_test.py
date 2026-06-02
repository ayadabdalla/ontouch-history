"""
Camera orientation test — standalone minimal scene, no robot.

Places a sphere at 5 world-space offsets relative to each DIGIT camera and
renders the depth image. Labels each tile with the world-space direction so
you can directly read off: "world +X appears on which side of the image?"

The cameras use the exact same euler angles as in the robot XML:
  Left  camera: euler="1.5708 0 0"  (just Rx90 in world)
  Right camera: euler of right finger body (Ry180) composed with Rx90

Saved to /tmp/orientation_test.png — open in VS Code.

Run:
    /opt/ontouch/bin/python /ontouch/touch/virtual/model_based/vision2touch/scripts/orientation_test.py
"""
import numpy as np
import cv2
import mujoco as mj

OUTPUT       = "/tmp/orientation_test.png"
RENDER_W     = 240
RENDER_H     = 320
FOVY         = 60
SPHERE_R     = 0.012   # 12 mm sphere
DEPTH        = 0.07    # 7 cm in front of camera (along world +Y — see below)
OFFSET       = 0.015   # 15 mm offset per test case

# Both cameras look along world +Y after their euler rotations.
# Left camera  (Rx90):         right=+X  up=+Z  forward=+Y
# Right camera (Ry180 @ Rx90): right=-X  up=-Z  forward=+Y
# Sphere test positions: camera at origin, sphere at Y=DEPTH + world offset.
# Labeled by world-space direction so results are unambiguous.
TEST_CASES = [
    ("CENTER",   0,        0),         # (world X offset, world Z offset)
    ("World+X", +OFFSET,   0),
    ("World-X", -OFFSET,   0),
    ("World+Z",  0,       +OFFSET),
    ("World-Z",  0,       -OFFSET),
]

# ── Left camera: euler="1.5708 0 0" in world (no parent body)
# ── Right camera: parent Ry(180°) + local Rx(90°) → xyaxes="-1 0 0  0 0 -1"
#    (local-x in world = [-1,0,0], local-y in world = [0,0,-1])
CAMERAS = {
    "cam_LEFT  (euler Rx90)":  dict(euler="1.5708 0 0"),
    "cam_RIGHT (Ry180+Rx90)":  dict(xyaxes="-1 0 0 0 0 -1"),
}


def make_xml(cam_attr: dict) -> str:
    attr_str = " ".join(f'{k}="{v}"' for k, v in cam_attr.items())
    return f"""
<mujoco model="orientation_test">
  <compiler angle="radian"/>
  <option gravity="0 0 0"/>
  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8" specular="0.1 0.1 0.1"/>
  </visual>
  <worldbody>
    <light pos="1 1 1" dir="-1 -1 -1" diffuse="1 1 1"/>
    <light pos="-1 1 1" dir="1 -1 -1" diffuse="0.6 0.6 0.6"/>
    <camera name="digit_cam" pos="0 0 0" fovy="{FOVY}" {attr_str}/>
    <body name="sphere" pos="0 {DEPTH} 0">
      <geom type="sphere" size="{SPHERE_R}" rgba="1 0.3 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def render_depth(model, data, x_off, z_off):
    """Set sphere position, run FK, render depth."""
    body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "sphere")
    model.body_pos[body_id] = [x_off, DEPTH, z_off]
    mj.mj_forward(model, data)

    renderer = mj.Renderer(model, width=RENDER_W, height=RENDER_H)
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="digit_cam")
    depth_m = renderer.render()
    renderer.disable_depth_rendering()
    renderer.close()
    return depth_m


def depth_to_tile(depth_m, label):
    """Clip to sphere zone, colourise, draw crosshair, add label banner."""
    near = (DEPTH - SPHERE_R * 2) * 1          # metres → keep as metres for clip
    far  = (DEPTH + SPHERE_R * 2 + 0.05)
    clipped = np.clip(depth_m, near, far)
    u8 = ((clipped - near) / (far - near) * 255).astype(np.uint8)
    tile = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)

    h, w = tile.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(tile, (cx - 12, cy), (cx + 12, cy), (255, 255, 255), 1)
    cv2.line(tile, (cx, cy - 12), (cx, cy + 12), (255, 255, 255), 1)

    banner = np.full((24, w, 3), 25, dtype=np.uint8)
    cv2.putText(banner, label, (4, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([banner, tile])


rows = []
for cam_label, cam_attr in CAMERAS.items():
    xml   = make_xml(cam_attr)
    model = mj.MjModel.from_xml_string(xml)
    data  = mj.MjData(model)

    # print camera world axes for reference
    mj.mj_forward(model, data)
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "digit_cam")
    mat = data.cam_xmat[cam_id].reshape(3, 3)
    # columns = local axes in world (R transforms local→world)
    print(f"\n{cam_label}")
    print(f"  right  (local +X in world) = {mat[:, 0].round(3)}")
    print(f"  up     (local +Y in world) = {mat[:, 1].round(3)}")
    print(f"  behind (local +Z in world) = {mat[:, 2].round(3)}")
    print(f"  → looks along             = {(-mat[:, 2]).round(3)}")

    tiles = []
    for label, x_off, z_off in TEST_CASES:
        depth = render_depth(model, data, x_off, z_off)
        tiles.append(depth_to_tile(depth, label))

    row = np.hstack(tiles)
    hdr = np.full((28, row.shape[1], 3), 15, dtype=np.uint8)
    cv2.putText(hdr, cam_label, (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 230, 150), 1)
    rows.append(np.vstack([hdr, row]))

result = np.vstack(rows)
cv2.imwrite(OUTPUT, result)
print(f"\nSaved: {OUTPUT}")
print("Read result: for each camera row, does World+X appear on the right or left?")
