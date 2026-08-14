import os

os.environ.pop("WAYLAND_DISPLAY", None)

import cv2
import numpy as np
from omegaconf import OmegaConf

from hardware.cameras.calibration.scripts.kalibr_detector import RealSenseCamera

repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# camera_name = "orbbec"
# # load the previously saved transform
# T = np.load(
#     f"{repository_directory}/data/calibration/{camera_name}/robotbase_camera_transform_{camera_name}_fr4.npy",
#     allow_pickle=True,
# )
# # create point cloud using the rgbd images in the folder
# rgb = cv2.imread(
#     "/home/ayad/ontouch/test_overlay/Color_1920x1080_275931471ms_e00000_00000.png",
# )
# # convert to rgb
# rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
# depth = np.load("/home/ayad/ontouch/test_overlay/extracted_RawDepth_275931472ms_e00000_00000.raw.npy",allow_pickle=False)

T =np.load(f"{repository_directory}/data/rs_D405/robotbase_camera_transform_rs_D405_fr4.npy", allow_pickle=True)
rs_camera = RealSenseCamera()
# build config from yaml file
config_path = f"{repository_directory}/scripts/conf/kalibr.yaml"
cfg = OmegaConf.load(config_path)
rs_camera.initialize_stream(cfg.serial,cfg=cfg)
rgb, depth, scale = rs_camera.get_aligned_rgbd()
intrinsics = rs_camera.get_intrinsics()
print("Intrinsics:", intrinsics)
cx = intrinsics["ppx"]
cy = intrinsics["ppy"]
fx = intrinsics["fx"]
fy = intrinsics["fy"]
# print(fx, fy, cx, cy)
# cv2.imshow("rgb", rgb)
# cv2.imshow("depth", depth)
# cv2.waitKey(0)

import open3d as o3d
#create o3d depth image
depth_image = o3d.geometry.Image(depth)
# create o3d rgb image
# convert to c style rgb
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
rgb = rgb.astype(np.uint8)
# create o3d image
rgb_image = o3d.geometry.Image(rgb)
# create o3d rgbd image
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    rgb_image, depth_image, convert_rgb_to_intensity=False
)
# create o3d point cloud
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd_image,
    o3d.camera.PinholeCameraIntrinsic(
        width=cfg.width,
        height=cfg.height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    ),
)
# display the point cloud
# transform the point cloud to the robot base frame
pcd = pcd.transform(T)

# create a coordinate frame
print("center",pcd.get_center())
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0, 0, 0])

# visualize both
# o3d.visualization.draw_geometries([pcd_translation,pcd])
# add the coordinate frame to the point cloud
o3d.visualization.draw_geometries([coordinate_frame,pcd])
# visualize the origin of the point cloud