import numpy as np
import open3d as o3d
import cv2

from perception.feature_matching.roma_session import norm_to_px
def render_geometry_from_camera(geom,
                                K, width, height,
                                T_cam_world,
                                background=(1, 1, 1, 1)):
    """
    Renders color+depth of `geom` from a pinhole camera defined by intrinsics K and extrinsics T_cam_world.
    Returns: color (H,W,3 uint8 BGR), depth (H,W float32, meters)
    """
    # Offscreen renderer
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    # convert background to a 4,1 np nd array
    background = np.array(background, dtype=float).reshape(4, 1)
    scene.set_background(color=background)
    # Lighting/material
    mtl = o3d.visualization.rendering.MaterialRecord()
    mtl.shader = "defaultUnlit"

    # Ensure geometry is in a scene geometry type
    if isinstance(geom, o3d.geometry.PointCloud):
        # For point clouds, set a point size so it renders densely
        mtl.point_size = 4.0
        # color material black 
        mtl.base_color = (0, 0, 0, 1)
        scene.add_geometry("target", geom, mtl)
    elif isinstance(geom, o3d.geometry.TriangleMesh):
        if not geom.has_vertex_normals():
            geom.compute_vertex_normals()
        scene.add_geometry("target", geom, mtl)
    else:
        raise TypeError("Unsupported geometry type for rendering.")

    fx, fy, cx, cy = K
    intrinsics = o3d.camera.PinholeCameraIntrinsic()
    intrinsics.set_intrinsics(width, height, fx, fy, cx, cy)

    # Open3D expects camera in world coordinates; provide its pose
    cam = o3d.camera.PinholeCameraParameters()
    cam.intrinsic = intrinsics
    cam.extrinsic = np.linalg.inv(T_cam_world)  # Open3D uses world→cam extrinsic
    renderer.setup_camera(cam.intrinsic, cam.extrinsic)

    # Render
    color_o3d = renderer.render_to_image()
    depth_o3d = renderer.render_to_depth_image(z_in_view_space=True)  # meters in world units

    color = np.asarray(color_o3d)[:, :, ::-1].copy()  # to BGR for OpenCV
    depth = np.asarray(depth_o3d).astype(np.float32)

    return color, depth

def pick_pixels_with_opencv(color_bgr, window_name="Pick target points: click to add, 'u' undo, 'q' done, 'c' clear"):
    """
    Shows the color image and lets the user pick pixels.
    Returns: list of (u, v) integer pixel coords.
    """
    picks = []
    disp = color_bgr.copy()

    def redraw():
        vis = color_bgr.copy()
        for i, (u, v) in enumerate(picks):
            cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
            cv2.putText(vis, f"{i}", (u+5, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2, cv2.LINE_AA)
            cv2.putText(vis, f"{i}", (u+5, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        return vis

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            picks.append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        vis = redraw()
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('u'):
            if picks:
                picks.pop()
        elif key == ord('c'):
            picks.clear()

    cv2.destroyWindow(window_name)
    return picks

def backproject_pixels_to_3d(pixels, depth, K, T_cam_world):
    """
    Given pixel coords and depth image, backproject to 3D world coordinates.
    Skips pixels with invalid depth (0 or NaN); returns list with None for invalids.
    """
    fx, fy, cx, cy = K
    pts_world = []
    for (u, v) in pixels:
        if v < 0 or v >= depth.shape[0] or u < 0 or u >= depth.shape[1]:
            pts_world.append(None); continue
        z = float(depth[v, u])
        if not np.isfinite(z) or z <= 0:
            pts_world.append(None); continue
        x = (u - cx) * z / fx # Convert to meters
        y = (v - cy) * z / fy # Convert to meters
        pt_cam = np.array([x, y, z, 1.0])
        pt_world = T_cam_world @ pt_cam
        pts_world.append(pt_world[:3])
    return pts_world

def map_points_to_pcd_indices(pts_world, pcd, radius=None):
    """
    For each 3D world point, find nearest index in point cloud.
    Optionally enforce a radius (meters) to reject far matches -> returns None in that case.
    """
    # Build KD-tree
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    indices = []
    pcd_points = np.asarray(pcd.points)
    for pt in pts_world:
        if pt is None:
            indices.append(None); continue
        pt = np.asarray(pt, dtype=np.float64)
        [k, idx, dist2] = pcd_tree.search_knn_vector_3d(pt, 1)
        if k == 0:
            indices.append(None); continue
        if radius is not None and np.sqrt(dist2[0]) > radius:
            indices.append(None); continue
        indices.append(idx[0])
    return indices

def pick_reference_indices_on_image_from_camera(target_pcd,
                                                K, width, height,
                                                T_cam_world,
                                                match_radius=None):
    """
    Convenience wrapper: render -> pick pixels -> backproject -> nearest index on PCD.
    Returns: np.ndarray of selected indices (ints). Invalid picks are dropped with a warning.
    """
    color, depth = render_geometry_from_camera(target_pcd, K, width, height, T_cam_world)
    pixels = pick_pixels_with_opencv(color)
    pts_world = backproject_pixels_to_3d(pixels, depth, K, T_cam_world)
    idxs = map_points_to_pcd_indices(pts_world, target_pcd, radius=match_radius)

    # Filter invalids
    valid = [i for i in idxs if i is not None]
    if len(valid) < len(idxs):
        print(f"Warning: {len(idxs) - len(valid)} picks were invalid (no depth / no nearby 3D point).")
    if not valid:
        return np.array([], dtype=np.int64)
    return np.array(valid, dtype=np.int64)

def roma_set_image_from_active(controller, role: str) -> None:
    """
    role: 'A' or 'B' – capture the current active camera RGB frame into RoMa image A/B.
    """
    if controller.current_color_image is None:
        print("[RoMa] No current color image to set.")
        return
    if controller.roma is None:
        print("[RoMa] Not initialized.")
        return

    img_bgr = cv2.cvtColor(controller.current_color_image, cv2.COLOR_RGB2BGR)

    # if mask available mask the image
    if controller.enable_sam2 and controller.sam2_segmentators.get(controller.active_camera):
        mask = controller.sam2_segmentators[controller.active_camera].get_best_mask()
        if mask is not None:
            img_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
            # convert all black pixels to white
            img_bgr[mask == 0] = [255, 255, 255]

    if role.upper() == 'A':
        controller.roma_imgA_src = controller.active_camera
        if controller.roma.imgB_bgr is None:
            # set both to allow immediate side-by-side preview if needed
            controller.roma.set_images(img_bgr, img_bgr)
        else:
            controller.roma.set_images(img_bgr, controller.roma.imgB_bgr)
        print(f"[RoMa] Set image A from {controller.roma_imgA_src}")
    elif role.upper() == 'B':
        controller.roma_imgB_src = controller.active_camera
        if controller.roma.imgA_bgr is None:
            controller.roma.set_images(img_bgr, img_bgr)
        else:
            controller.roma.set_images(controller.roma.imgA_bgr, img_bgr)
        print(f"[RoMa] Set image B from {controller.roma_imgB_src}")
    else:
        print("[RoMa] role must be 'A' or 'B'.")

def roma_set_image_from_image(controller, role: str, img_rgb: np.ndarray) -> None:
    """
    role: 'A' or 'B' – set the given RGB image into RoMa image A/B.
    img_rgb: HxWx3 RGB image as numpy array.
    """
    if img_rgb is None:
        print("[RoMa] Given image is None.")
        return
    if controller.roma is None:
        print("[RoMa] Not initialized.")
        return

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    if role.upper() == 'A':
        controller.roma_imgA_src = "given"
        if controller.roma.imgB_bgr is None:
            # set both to allow immediate side-by-side preview if needed
            controller.roma.set_images(img_bgr, img_bgr)
        else:
            controller.roma.set_images(img_bgr, controller.roma.imgB_bgr)
        print(f"[RoMa] Set image A from given image")
    elif role.upper() == 'B':
        controller.roma_imgB_src = "given"
        if controller.roma.imgA_bgr is None:
            controller.roma.set_images(img_bgr, img_bgr)
        else:
            controller.roma.set_images(controller.roma.imgA_bgr, img_bgr)
        print(f"[RoMa] Set image B from given image")
    else:
        print("[RoMa] role must be 'A' or 'B'.")

def roma_launch_clicks_and_run(controller) -> bool:
    """
    Launch the click UI on image A, run matching, sample B points, and build viz.
    Returns True if successful.
    """
    if controller.roma is None or controller.roma.imgA_bgr is None or controller.roma.imgB_bgr is None:
        print("[RoMa] Set both images A and B first (keys 4 then 5).")
        return False

    roma_choice_success, pts = controller.roma.launch_click_ui_and_set_queries()
    if not roma_choice_success:
        print("[RoMa] Click collection canceled or no points.")
        return False
    # Execute RoMa and sample
    try:
        res = controller.roma.run_full()
    except Exception as e:
        print(f"[RoMa] run failed: {e}")
        return False

    controller.roma_viz = res.get('viz', None)
    controller.roma_queries_px = controller.roma.queries_px_A.tolist() if controller.roma.queries_px_A is not None else None
    print(f"[RoMa] Matched {0 if res['b_points_px'] is None else len(res['b_points_px'])} points.")
    return True

def roma_show_window(controller) -> None:
    """Show (or refresh) the RoMa side-by-side viz window."""
    if controller.roma_viz is None:
        print("[RoMa] Nothing to show yet. Run matching (key 6).")
        return
    cv2.namedWindow(controller.roma_window_title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.imshow(controller.roma_window_title, controller.roma_viz)

def roma_push_matches_to_tracker(controller) -> None:
    """
    If pose reconstructor is active, push the 2D-2D correspondences to your
    object_observation_keypoints store for the currently active camera.
    """
    if controller.roma is None or controller.roma.sampled_B_norm is None or controller.roma.sampled_cert is None:
        print("[RoMa] No sampled matches to push.")
        return
    if not (controller.enable_3D_pose_tracker and controller.pose_reconstructor):
        print("[RoMa] Pose reconstructor not enabled.")
        return

    # Convert sampled certainties to a simple visibility mask
    cert = controller.roma.sampled_cert.detach().cpu().numpy()
    H, W = controller.roma.H_out, controller.roma.W_out
    b_px = norm_to_px(controller.roma.sampled_B_norm, H, W).detach().cpu().numpy().astype(np.int32)        

    vis_mask = cert >= controller.roma_certainty_thresh
    pts = []
    for i, keep in enumerate(vis_mask):
        if not keep:
            pts.append([None, None])
        else:
            x, y = int(b_px[i, 0]), int(b_px[i, 1])
            pts.append([x, y])

    # Store as object_observation_keypoints (your code expects a list of [x,y] or None)
    controller.object_observation_keypoints = pts
    print(f"[RoMa] Pushed {sum(vis_mask)} / {len(pts)} visible matches to object_observation_keypoints.")
