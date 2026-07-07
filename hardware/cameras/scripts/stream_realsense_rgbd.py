# double click ctrl+c to stop the camera streaming
import os
import logging
import cv2
import numpy as np
from omegaconf import OmegaConf
from hardware.cameras.realsense import RealSenseCamera

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

cameras_info = {
    # "D435_0": "243522070364",
    "D435_1": "244222071045",
    # "D435_2": "243522070385",
    "D405": "218622278131"
}
config ={
    "width": 640,
    "height": 480,
    "fps": 30,
}
cfg = OmegaConf.create(config)
cameras ={}
# get directry of this script
script_directory = os.path.dirname(os.path.abspath(__file__))
for camera_name, serial_number in cameras_info.items():
    cameras[camera_name] = RealSenseCamera()
    cameras[camera_name].initialize_stream(serial_number=serial_number,cfg=cfg)

while True:
    for camera_name in cameras.keys():
        color, depth, depth_scale = cameras[camera_name].get_aligned_rgbd()
        # convert to rgb
        if color is None:
            continue

        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        cv2.imshow("depth", depth)
        cv2.imshow("color", color)
        cv2.waitKey(1)
        if cv2.waitKey(1) != -1:
            break
        # save_images = input("Do you want to save the images? (y/n): ")
        # if save_images.lower() == 'y':
        #     # save image
        #     cv2.imwrite(f"{script_directory}/{camera_name}_color.png", color)
        #     # save the depth image using numpy and also save the depth scale
        #     np.save(f"{script_directory}/{camera_name}_depth.npy", depth)
        #     print(np.load(f"{script_directory}/{camera_name}_depth.npy").shape)
        #     with open(f"{script_directory}/{camera_name}_depth_scale.txt", 'w') as f:
        #         f.write(str(depth_scale))
        #     print("Images saved.")
        else:
            print("Images not saved.")
