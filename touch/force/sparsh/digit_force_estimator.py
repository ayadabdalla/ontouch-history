import multiprocessing as mp
import signal
from functools import partial
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
from tactile_ssl.downstream_task import ForceFieldDecoder, ForceFieldModule
from tactile_ssl.model import vit_base, vit_large, vit_small

_VIT_FACTORY = {
    "small": vit_small,
    "base": vit_base,
    "large": vit_large,
}

_SSL_LOSS_DEFAULTS = {
    "with_mask_supervision": False,
    "with_sl_supervision": False,
    "with_ssim": True,
    "disparity_smoothness": 1e-3,
    "min_depth": 0.1,
    "max_depth": 100.0,
}


class SparshForceEstimator:
    """Loads a Sparsh ForceFieldModule from checkpoints and runs force field prediction."""

    def __init__(
        self,
        task_checkpoint: Union[str, Path],
        encoder_checkpoint: Union[str, Path],
        encoder_type: str = "dino",
        ssl_model_size: str = "base",
        img_size: Tuple[int, int] = (224, 224),
        in_chans: int = 6,
        device: Union[str, torch.device, None] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if ssl_model_size not in _VIT_FACTORY:
            raise ValueError(
                f"Unknown ssl_model_size '{ssl_model_size}'. Known: {list(_VIT_FACTORY)}"
            )

        self._ssl_model_size = ssl_model_size
        self._img_size = img_size

        ssl_config = {
            "img_sz": list(img_size),
            "pose_estimator": {"num_encoder_layers": 18},
            "loss": _SSL_LOSS_DEFAULTS,
        }
        encoder = _VIT_FACTORY[ssl_model_size](
            img_size=list(img_size),
            in_chans=in_chans,
            pos_embed_fn="sinusoidal",
            num_register_tokens=1,
        )
        decoder = ForceFieldDecoder(
            image_size=(in_chans, img_size[0], img_size[1]),
            embed_dim=ssl_model_size,
        )
        self.model = ForceFieldModule(
            model_encoder=encoder,
            model_task=decoder,
            optim_cfg=partial(torch.optim.Adam, lr=1e-4),
            scheduler_cfg=None,
            checkpoint_encoder=str(encoder_checkpoint),
            checkpoint_task=str(task_checkpoint),
            train_encoder=False,
            encoder_type=encoder_type,
            ssl_config=ssl_config,
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, mode: str = "normal_shear"
    ) -> Dict[str, torch.Tensor]:
        """[B, C, H, W] → dict with 'normal' and/or 'shear' keys."""
        return self.model(x.to(self.device), mode=mode)

    def __repr__(self) -> str:
        return (
            f"SparshForceEstimator(device={self.device}, "
            f"ssl_model_size={self._ssl_model_size!r}, img_size={self._img_size})"
        )


def _sparsh_worker_loop(
    task_checkpoint, encoder_checkpoint, encoder_type, ssl_model_size,
    img_size, in_chans, device, req_q, res_q,
):
    # mp.get_context("spawn") does not give this process its own process
    # group, so a Ctrl+C at the terminal delivers SIGINT here too — not just
    # to the parent. Python's default SIGINT handler raises KeyboardInterrupt,
    # which is a BaseException and slips past the `except Exception` guards
    # below, killing this process mid-request without going through
    # SparshForceEstimatorProcess.close()'s normal shutdown. That abrupt exit
    # is what the multiprocessing resource_tracker reports as leaked
    # semaphores. Ignore SIGINT here; the parent is the only one allowed to
    # stop this loop, via the None sentinel sent by close().
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        estimator = SparshForceEstimator(
            task_checkpoint=task_checkpoint,
            encoder_checkpoint=encoder_checkpoint,
            encoder_type=encoder_type,
            ssl_model_size=ssl_model_size,
            img_size=img_size,
            in_chans=in_chans,
            device=device,
        )
    except Exception as e:
        res_q.put(("error", repr(e)))
        return
    res_q.put(("ready", None))

    while True:
        item = req_q.get()
        if item is None:
            break
        x_np, mode = item
        try:
            out = estimator.predict(torch.from_numpy(x_np), mode=mode)
            res_q.put(("ok", {k: v.cpu().numpy() for k, v in out.items()}))
        except Exception as e:
            res_q.put(("error", repr(e)))


class SparshForceEstimatorProcess:
    """Runs SparshForceEstimator.predict() in a dedicated child process.

    Drop-in replacement for SparshForceEstimator — same predict()/__repr__
    surface — for callers that also own a DigitSensor in the same process.
    DIGIT streams raw (non-MJPEG) V4L2 frames with no per-frame resync
    marker: if the sensor's background capture thread misses its USB read
    window because the process it lives in is busy (e.g. running this
    model's forward pass), the next frame lands byte-shifted and the image
    rolls. A background thread isn't enough isolation since it still shares
    the process's GIL/scheduling; running predict() in a separate OS process
    removes it from contention entirely.
    """

    def __init__(
        self,
        task_checkpoint: Union[str, Path],
        encoder_checkpoint: Union[str, Path],
        encoder_type: str = "dino",
        ssl_model_size: str = "base",
        img_size: Tuple[int, int] = (224, 224),
        in_chans: int = 6,
        device: Union[str, torch.device, None] = None,
        startup_timeout: float = 120.0,
    ):
        self._ssl_model_size = ssl_model_size
        self._img_size = img_size

        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._res_q = ctx.Queue()
        self._proc = ctx.Process(
            target=_sparsh_worker_loop,
            args=(
                str(task_checkpoint), str(encoder_checkpoint), encoder_type,
                ssl_model_size, img_size, in_chans,
                str(device) if device is not None else None,
                self._req_q, self._res_q,
            ),
            daemon=True,
        )
        self._proc.start()

        status, payload = self._res_q.get(timeout=startup_timeout)
        if status != "ready":
            self._proc.terminate()
            raise RuntimeError(f"Sparsh worker process failed to start: {payload}")

    def predict(
        self, x: torch.Tensor, mode: str = "normal_shear"
    ) -> Dict[str, torch.Tensor]:
        """[B, C, H, W] → dict with 'normal' and/or 'shear' keys."""
        if not self._proc.is_alive():
            raise RuntimeError("Sparsh worker process has died")
        self._req_q.put((x.cpu().numpy(), mode))
        status, payload = self._res_q.get()
        if status != "ok":
            raise RuntimeError(f"Sparsh worker predict() failed: {payload}")
        return {k: torch.from_numpy(v) for k, v in payload.items()}

    def close(self) -> None:
        if self._proc.is_alive():
            self._req_q.put(None)
            self._proc.join(timeout=5.0)

        # Actively release the queues now instead of leaving them referenced
        # (and therefore still registered with the multiprocessing
        # resource_tracker) for the rest of the caller's shutdown sequence.
        # Joining the process alone doesn't do this — the Queues' internal
        # SemLocks only get unregistered when they're actually garbage
        # collected, which won't happen while self._req_q/_res_q still hold
        # references. A caller like the collection script's cleanup() can run
        # a slow, memory-heavy save step after this returns; if something
        # SIGKILLs the process during that window (nothing catches SIGKILL —
        # not even this method), these are exactly the semaphores that show
        # up as "leaked" even though the worker itself shut down cleanly.
        for q in (self._req_q, self._res_q):
            try:
                q.close()
                q.join_thread()
            except Exception:
                pass
        self._req_q = None
        self._res_q = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"SparshForceEstimatorProcess(pid={self._proc.pid}, "
            f"ssl_model_size={self._ssl_model_size!r}, img_size={self._img_size})"
        )
