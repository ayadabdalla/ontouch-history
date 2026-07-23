import io
import time
from collections import deque
from typing import Dict, List, Optional, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from touch.base import TactileSensorInterface
from touch.force.sparsh.digit_inputs_builder import SparshInputBuilder, compute_diff
from touch.force.sparsh.digit_force_estimator import (
    SparshForceEstimator,
    SparshForceEstimatorProcess,
)


class SparshForceController:
    """
    Multi-sensor force controller using Sparsh force field estimation.

    Runs normal and shear force field prediction across N sensors and
    applies a PD controller on the gripper to regulate contact force.
    """

    def __init__(
        self,
        force_model: Union[SparshForceEstimator, SparshForceEstimatorProcess],
        sensors: List[SparshInputBuilder],
        robot=None,
        force_controller_parameters: Optional[dict] = None,
        sensor_combination_method: str = "min",
        sensor_weights: Optional[List[float]] = None,
        contact_threshold: Optional[float] = None,
    ):
        """
        Args:
            force_model: Force field estimator.
            sensors: One SparshInputBuilder per tactile sensor.
            robot: Optional FrankaRPCClient for gripper control.
            force_controller_parameters: PD gains and force targets. Keys:
                kp_slow, kp_fast, kd, target_normal_max, target_shear_mean,
                target_shear_max, delta_error_threshold,
                delta_shear_error_threshold, error_threshold.
            sensor_combination_method: How to merge outputs across sensors.
                One of "min", "max", "average", "sum", "concat", "separate".
            sensor_weights: Per-sensor weights for the "average" method.
            contact_threshold: Std-dev threshold below which a sensor is
                considered not in contact. Defaults to 0.017.
        """
        self._model = force_model
        self._sensors = sensors
        self._robot = robot
        self._force_params = force_controller_parameters or {}
        self._combination_method = sensor_combination_method
        n = len(sensors)
        self._weights = sensor_weights or [1.0] * n

        self._contact_threshold = contact_threshold if contact_threshold is not None else 0.017

        self._img_buffers = [deque(maxlen=5) for _ in range(n)]
        self._bg_templates: List[torch.Tensor] = []
        self._set_bg_templates()

    # -- Initialisation -------------------------------------------------------

    def _set_bg_templates(self):
        """Pre-compute per-sensor background templates via one model forward pass."""
        for builder in self._sensors:
            bg = compute_diff(builder.bg, builder.bg)
            bg_pil = Image.fromarray(bg)
            bg_t = builder.transform_resize(bg_pil).unsqueeze(0)
            bg_t = torch.cat([bg_t, bg_t], dim=1)
            outputs = self._model.predict(bg_t)
            template = self._normalize_image(outputs["normal"]).squeeze()
            self._bg_templates.append(template)

    # -- Force control loop ---------------------------------------------------

    def run(self, max_steps: Optional[int] = None) -> list:
        """
        Run the force control loop until the controller stabilizes.

        Args:
            max_steps: Exit after this many steps regardless of stabilization.
                       Useful when running without a robot for observation only.

        Returns a list of per-frame tactile image lists (one entry per sensor).
        """
        border, ratio, clip = 15, 1.0, 50
        prev_error = 0.0
        prev_shear_error = 0.0
        prev_shear_error_max = 0.0
        buffer: list = []
        shear_buffer: list = []
        shear_buffer_max: list = []
        tactile_images: list = []
        init_done = False
        step = 0

        n = len(self._sensors)
        print(
            f"Multi-Sparsh demo starting with {n} sensor(s). "
            f"Combination: {self._combination_method}."
        )
        print("Starting range calibration … Please do not touch the sensors.")

        for _ in range(5):
            for i, builder in enumerate(self._sensors):
                inputs = builder.get_model_inputs()
                img_fg = inputs["image"][0:3].permute(1, 2, 0).cpu().numpy()
                img_fg = cv2.GaussianBlur(img_fg, (5, 5), 0)
                self._img_buffers[i].append(img_fg)
            time.sleep(0.1)

        while True:
            if max_steps is not None and step >= max_steps:
                return tactile_images
            step += 1
            all_inputs = [b.get_model_inputs() for b in self._sensors]
            current_imgs = [inp["current_image_color"] for inp in all_inputs]
            tactile_images.append(list(current_imgs))

            sensor_outputs: Dict = {}
            sensor_normals: list = []
            sensor_shears: list = []

            for i, inputs in enumerate(all_inputs):
                x_bg = inputs["image_bg"].unsqueeze(0)
                out_normal = self._model.predict(x_bg, mode="normal")

                x = inputs["image"].unsqueeze(0)
                img_fg = inputs["image"][0:3].permute(1, 2, 0).cpu().numpy()
                img_fg = cv2.GaussianBlur(img_fg, (5, 5), 0)
                self._img_buffers[i].append(img_fg)
                out_shear = self._model.predict(x, mode="shear")

                sensor_outputs[f"sensor_{i}"] = {
                    "normal": out_normal["normal"],
                    "shear": out_shear["shear"],
                }

                normal_unmask = self._normalize_image(out_normal["normal"])
                if normal_unmask.mean() > 0.4:
                    normal_unmask = 1.0 - normal_unmask

                mask = self._normal2mask(
                    normal_unmask, self._bg_templates[i], border, ratio, clip
                )
                avg_img = np.mean(np.array(self._img_buffers[i]), axis=0)
                if avg_img.std() <= self._contact_threshold:
                    mask = torch.zeros_like(mask)

                normal = (normal_unmask * mask).cpu().numpy().squeeze()
                normal = cv2.dilate(normal, np.ones((5, 5), np.uint8), iterations=3)
                normal = cv2.erode(normal, np.ones((5, 5), np.uint8), iterations=2)
                normal = cv2.GaussianBlur(normal, (15, 15), 0)

                shear = (
                    out_shear["shear"].cpu().detach().squeeze().permute(1, 2, 0).numpy()
                )
                sensor_normals.append(normal)
                sensor_shears.append(shear)

            if not sensor_normals:
                continue

            if not init_done:
                self._init_shear_multi(sensor_shears, sensor_normals)
                init_done = True
                print("Calibration completed.")

            self.update_shear_multi(sensor_shears, sensor_normals)

            # Display combined visualization
            img_size = (240 * 3, 320 * 3)
            b = 10
            font = cv2.FONT_HERSHEY_SIMPLEX
            org = (15, 35)
            for i, raw_img in enumerate(current_imgs):
                rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, img_size).astype(np.uint8)
                im_n = cv2.resize(sensor_normals[i], img_size)
                im_n = cv2.applyColorMap(
                    (im_n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
                )
                for panel, label in [(rgb, f"Sensor {i}"), (im_n, f"Normal {i}")]:
                    panel = cv2.copyMakeBorder(
                        panel, b, b, b, b, cv2.BORDER_CONSTANT, value=[255, 255, 255]
                    )
                    cv2.putText(panel, label, org, font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            # Combine sensor outputs
            if self._combination_method == "separate":
                combined_normal = sensor_outputs["sensor_0"]["normal"]
                combined_shear = sensor_shears[0]
            else:
                combined_normal = self._combine_outputs(sensor_outputs, "normal")
                if self._combination_method == "average":
                    weights = self._weights[: len(sensor_shears)]
                    combined_shear = np.average(sensor_shears, axis=0, weights=weights)
                elif self._combination_method == "max":
                    combined_shear = np.max(sensor_shears, axis=0)
                elif self._combination_method == "sum":
                    combined_shear = np.sum(sensor_shears, axis=0)
                else:
                    combined_shear = sensor_shears[0]

            normal_np = combined_normal.cpu().detach().numpy()
            print(
                f"Normal max: {normal_np.max():.4f} | mean: {normal_np.mean():.4f} | "
                f"Shear max: {combined_shear.max():.4f} | mean: {combined_shear.mean():.4f}"
            )

            thresh = self._force_params.get("error_threshold", 0.003)
            target_normal_max = self._force_params.get("target_normal_max", 0.075)
            target_shear_max = self._force_params.get("target_shear_max", 0.33)
            target_shear_mean = self._force_params.get("target_shear_mean", 0.045)
            kp = self._force_params.get("kp_slow", 0.005)
            kd = self._force_params.get("kd", 0.002)

            error_mean = target_normal_max - float(normal_np.mean())
            error_max = target_normal_max - float(normal_np.max())
            shear_error_mean = target_shear_mean - float(combined_shear.mean())
            shear_error_max = target_shear_max - float(combined_shear.max())

            delta_error = error_mean - prev_error
            delta_shear_mean = shear_error_mean - prev_shear_error
            delta_shear_max = shear_error_max - prev_shear_error_max
            prev_error = error_mean
            prev_shear_error = shear_error_mean
            prev_shear_error_max = shear_error_max

            stabilized = (
                (len(buffer) >= 15 and np.mean(buffer[-15:]) < 0.0005)
                or (len(shear_buffer) >= 15 and np.mean(shear_buffer[-15:]) < 0.0002)
                or (len(shear_buffer_max) >= 15 and np.mean(shear_buffer_max[-15:]) < 0.0005)
            )
            if stabilized:
                print("controller stabilized")
                user_input = input("Press Enter to continue or type 'exit' to quit: ")
                if user_input.strip().lower() == "":
                    print("Done")
                    return tactile_images
            else:
                contact = (
                    (0 <= error_mean < thresh)
                    or (0 <= error_max < thresh)
                    or delta_error <= -thresh
                    or (0 <= shear_error_mean < thresh)
                    or (0 <= shear_error_max < thresh)
                    or delta_shear_mean <= -self._force_params.get("delta_error_threshold", 0.005)
                    or delta_shear_max <= -self._force_params.get("delta_shear_error_threshold", 0.03)
                )
                if contact:
                    kp = self._force_params.get("kp_slow", 0.005)
                    print("contact detected, slow mode")
                    buffer.append(error_mean)
                    shear_buffer.append(shear_error_mean)
                    shear_buffer_max.append(shear_error_max)
                elif error_mean >= thresh:
                    if len(buffer) < 10:
                        kp = self._force_params.get("kp_fast", 8)
                    else:
                        kp = self._force_params.get("kp_slow", 0.005)
                        print("entered slow mode many times, staying slow")

                adjustment = kp * error_mean + kd * delta_error
                self._adjust_gripper(-adjustment)
                time.sleep(1)
                print(
                    f"Gripper adjustment: {-adjustment:.4f} | "
                    f"Error mean: {error_mean:.4f} | Target: {target_normal_max:.4f}"
                )

    def run_model(self, max_steps: Optional[int] = None) -> dict:
        """
        Wrapper around run() that returns a result dict compatible with the
        collection script's _run_force_model() handler.

        Returns:
            {
                "tactile_images": list[list[np.ndarray]],  # per-frame, per-sensor
                "force_logs":     list[dict],               # reserved for future logging
            }
        """
        tactile_images = self.run(max_steps=max_steps)
        return {"tactile_images": tactile_images, "force_logs": []}

    # -- Sensor output combination --------------------------------------------

    def _combine_outputs(self, sensor_outputs: dict, key: str) -> torch.Tensor:
        values = [sensor_outputs[f"sensor_{i}"][key] for i in range(len(self._sensors))]
        if self._combination_method == "average":
            weighted = sum(w * v for w, v in zip(self._weights, values))
            return weighted / sum(self._weights[: len(values)])
        if self._combination_method == "max":
            return torch.max(torch.stack(values), dim=0)[0]
        if self._combination_method == "sum":
            return torch.sum(torch.stack(values), dim=0)
        if self._combination_method == "min":
            return torch.min(torch.stack(values), dim=0)[0]
        if self._combination_method == "concat":
            return torch.cat(values, dim=0)
        raise ValueError(f"Unknown combination method: {self._combination_method!r}")

    # -- Gripper control ------------------------------------------------------

    def _adjust_gripper(self, delta: float):
        if self._robot is None:
            return
        try:
            current = self._robot.call("get_gripper_width")["gripper_width"] / 0.08
            new = float(np.clip(current + delta, 0, 1)) * 0.08
            self._robot.call("set_gripper_width", new)
            print(f"Gripper: {current:.4f} → {new/0.08:.4f}")
        except Exception as e:
            print(f"Error adjusting gripper: {e}")

    # -- Post-processing utilities --------------------------------------------

    @staticmethod
    def _normalize_image(x: torch.Tensor) -> torch.Tensor:
        ma = float(x.max().cpu())
        mi = float(x.min().cpu())
        d = ma - mi if ma != mi else 1e5
        return torch.clamp((x - mi) / d, 0.0, 1.0)

    @staticmethod
    def _normal2mask(
        heightmap: torch.Tensor,
        bg_template: torch.Tensor,
        b: int,
        r: float,
        clip: float,
    ) -> torch.Tensor:
        hm = heightmap.squeeze()[b:-b, b:-b] * 255
        hm[hm < clip] = 0
        threshold = torch.clamp(torch.quantile(hm, 0.9) * r, 0, 240)
        contact = hm > threshold
        mask = torch.zeros_like(bg_template, dtype=torch.bool)
        mask[b:-b, b:-b] = contact
        return mask

    # -- Visualization --------------------------------------------------------

    def _init_shear_multi(self, shears, normals, margin=0, spacing=12):
        n = len(shears)
        if n == 1:
            self.fig, self.ax = plt.subplots()
            self.fig.patch.set_facecolor("black")
            self._ax_shears = [self._setup_shear_plot(shears[0], normals[0], self.ax, margin, spacing)]
        else:
            self.fig, axes = plt.subplots(1, n, figsize=(8 * n, 8))
            self.fig.patch.set_facecolor("black")
            self._ax_shears = []
            for i, ax in enumerate(axes):
                ax.set_title(f"Sensor {i}", color="white", fontsize=12)
                self._ax_shears.append(
                    self._setup_shear_plot(shears[i], normals[i], ax, margin, spacing)
                )

    def _setup_shear_plot(self, shear, normal, ax, margin=0, spacing=12):
        h, w = shear.shape[:2]
        nx = int((w - 2 * margin) / spacing)
        ny = int((h - 2 * margin) / spacing)
        x = np.linspace(margin, w - margin - 1, nx, dtype=np.int64)
        y = np.linspace(margin, h - margin - 1, ny, dtype=np.int64)
        s = shear[np.ix_(y, x)]
        u, v = s[:, :, 0], s[:, :, 1]
        m = normal[np.ix_(y, x)]

        eps = 1e-5
        u = np.clip(u / (20.0 + eps), -1.0, 1.0)
        v = np.clip(v / (20.0 + eps), -1.0, 1.0)
        uu, vv = u.copy(), v.copy()
        r = np.sqrt(u**2 + v**2)
        uu[r < 0.01] = 0.0
        vv[r < 0.01] = 0.0
        max_u = np.abs(uu).max() + eps
        max_v = np.abs(vv).max() + eps
        uu /= max_u
        vv /= max_v

        ax_shear = ax.quiver(
            y, x, uu, -vv, m,
            angles="uv", scale_units="dots", scale=0.025,
            width=0.007, cmap="inferno", edgecolor="face",
        )
        ax.set_ylim(sorted(ax.get_ylim(), reverse=True))
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = self.fig.colorbar(ax_shear, ax=ax, orientation="vertical")
        cbar.set_label("Normalized normal force", labelpad=0.05, fontsize=10, color="white")
        cbar.set_ticks([0, 1])
        cbar.ax.tick_params(labelcolor="white", labelsize=10)
        return ax_shear

    def update_shear_multi(self, shears, normals, margin=0, spacing=12):
        for i, (shear, normal) in enumerate(zip(shears, normals)):
            self._update_shear_plot(shear, normal, self._ax_shears[i], margin, spacing)
        self.fig.canvas.draw()
        with io.BytesIO() as buf:
            self.fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=150)
            buf.seek(0)
            return np.array(Image.open(io.BytesIO(buf.read())))

    @staticmethod
    def _update_shear_plot(shear, normal, ax_shear, margin=0, spacing=12):
        h, w = shear.shape[:2]
        nx = int((w - 2 * margin) / spacing)
        ny = int((h - 2 * margin) / spacing)
        x = np.linspace(margin, w - margin - 1, nx, dtype=np.int64)
        y = np.linspace(margin, h - margin - 1, ny, dtype=np.int64)
        s = shear[np.ix_(y, x)]
        u, v = s[:, :, 0], s[:, :, 1]
        m = normal[np.ix_(y, x)]

        eps = 1e-5
        u = np.clip(u / (20.0 + eps), -1.0, 1.0)
        v = np.clip(v / (20.0 + eps), -1.0, 1.0)
        uu, vv = u.copy(), v.copy()
        r = np.sqrt(u**2 + v**2)
        uu[r < 0.01] = 0.0
        vv[r < 0.01] = 0.0
        uu /= np.abs(uu).max() + eps
        vv /= np.abs(vv).max() + eps

        ax_shear.set_UVC(uu, -vv, m)
        ax_shear.set_clim(0.0, 1.0)


def demo(
    sparsh_cfg,
    robot,
    sensors: List[TactileSensorInterface],
    force_controller_parameters: Optional[dict] = None,
    *,
    run_model: bool = False,
) -> "SparshForceController":
    """
    Factory used by the collection script to build a SparshForceController.

    Args:
        sparsh_cfg:                  OmegaConf config with task_checkpoint,
                                     encoder_checkpoint, and optional encoder_type /
                                     ssl_model_size fields.
        robot:                       FrankaRPCClient for gripper control (may be None).
        sensors:                     List of connected TactileSensorInterface instances
                                     (DigitSensor or RemoteDigitSensor).
        force_controller_parameters: PD gains and force targets forwarded verbatim
                                     to SparshForceController.
        run_model:                   If True, start the control loop immediately
                                     (blocking). Pass False to get the controller
                                     back and call run_model() yourself.

    Returns:
        Configured SparshForceController (already running if run_model=True).
    """
    force_model = SparshForceEstimatorProcess(
        
        task_checkpoint=sparsh_cfg.task_checkpoint,
        encoder_checkpoint=sparsh_cfg.encoder_checkpoint,
        encoder_type=sparsh_cfg.get("encoder_type", "dino"),
        ssl_model_size=sparsh_cfg.get("ssl_model_size", "base"),
    )

    builders = [SparshInputBuilder(sensor=s) for s in sensors]

    controller = SparshForceController(
        force_model=force_model,
        sensors=builders,
        robot=robot,
        force_controller_parameters=force_controller_parameters or {},
    )

    if run_model:
        controller.run()

    return controller


def main():
    import argparse
    from pathlib import Path
    from hardware.robot.franka_rpc_client import FrankaRPCClient
    from touch.real.digit import DigitSensor
    from touch.real.digit_zmq_client import RemoteDigitSensor

    p = argparse.ArgumentParser(description="Sparsh force controller demo")
    p.add_argument(
        "--sensor-host",
        default=None,
        metavar="HOST",
        help="IP of the machine running digit_zmq_server.py. "
             "Omit to use local USB-connected sensors.",
    )
    p.add_argument(
        "--sensor-port",
        type=int,
        default=9100,
        metavar="PORT",
        help="RPC server port (default: 9100). Only used with --sensor-host.",
    )
    args = p.parse_args()

    output_dir = Path("/home/models/sparsh")
    checkpoints = sorted((output_dir / "checkpoints").glob("*.pth"))
    task_checkpoint = checkpoints[-1]
    encoder_checkpoint = output_dir / "checkpoints" / "dino_vitbase.ckpt"

    force_model = SparshForceEstimatorProcess(
        task_checkpoint=task_checkpoint,
        encoder_checkpoint=encoder_checkpoint,
    )

    serials = ["D20866", "D20955"]

    if args.sensor_host:
        digit_sensors: List[TactileSensorInterface] = [
            RemoteDigitSensor(host=args.sensor_host, port=args.sensor_port)
            for _ in serials
        ]
    else:
        digit_sensors = [DigitSensor(serial) for serial in serials]

    for s in digit_sensors:
        s.connect()

    sensors = [SparshInputBuilder(sensor=s) for s in digit_sensors]

    robot = FrankaRPCClient("http://172.29.4.15:8079/RPC2")
    robot.call("set_guiding_mode", True)

    force_controller_parameters = {
        "kp_slow": 0.0025,
        "kp_fast": 4,
        "kd": 0.001,
        "target_normal_max": 2 * (0.062 + 0.0042),
        "target_shear_mean": 2 * (0.03 + 0.0042),
        "target_shear_max": 2 * (0.25 + 0.03),
        "delta_error_threshold": 0.005,
        "delta_shear_error_threshold": 0.03,
        "error_threshold": 0.003,
    }

    controller = SparshForceController(
        force_model=force_model,
        sensors=sensors,
        robot=robot,
        force_controller_parameters=force_controller_parameters,
    )

    while True:
        tactile_images = controller.run()
        print(len(tactile_images))


if __name__ == "__main__":
    main()
