import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict

try:
    # Optional env hint for Apple Silicon fallbacks
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
except Exception:
    pass


# ----------------------- small helpers -----------------------

def _select_device(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def px_to_norm(kpts_px: np.ndarray, H: int, W: int) -> torch.Tensor:
    """(x_px, y_px) -> normalized [-1,1] coords for a frame of size (H,W)."""
    kpts_px = np.asarray(kpts_px, dtype=np.float32)
    x = (2.0 / W) * kpts_px[:, 0] - 1.0
    y = (2.0 / H) * kpts_px[:, 1] - 1.0
    return torch.from_numpy(np.stack([x, y], axis=-1)).float()


def norm_to_px(kpts_norm: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """normalized [-1,1] -> (x_px, y_px)."""
    # TODO:: Inverse warp
    x = (kpts_norm[:, 0] + 1.0) * (W / 2.0)
    y = (kpts_norm[:, 1] + 1.0) * (H / 2.0)
    return torch.stack([x, y], dim=-1)


# ======================= RoMaSession =========================

class RoMaSession:
    """
    UI-friendly wrapper around a RoMa outdoor matcher session.

    Responsibilities:
      - Lazy-load a RoMa outdoor model with configurable resolutions
      - Manage image pair A/B (setting, resizing to model output res)
      - Accept interactive or programmatic query points in A
      - Run matching once and sample B correspondences at the clicked points
      - Draw overlays and side-by-side visualizations with match lines

    Notes:
      - Inputs/outputs are OpenCV-style BGR images unless specified.
      - Supports optional tiny click UI; you can bypass with `set_queries()`.
      - This is a *pairwise* matcher (not streaming). Re-run after images/params change.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        coarse_res: int = 560,
        upsample_W: int = 1152,
        upsample_H: int = 864,
        certainty_threshold: float = 0,
        click_window_title_A: str = "Click points in A (Enter=done, q/Esc to cancel)",
    ) -> None:
        self.device_str = _select_device(device)
        self.device = torch.device(self.device_str)

        # Model config
        self.coarse_res = int(coarse_res)
        self.upsample_W = int(upsample_W)
        self.upsample_H = int(upsample_H)
        self.certainty_threshold = float(certainty_threshold)
        self.click_window_title_A = click_window_title_A

        # Model & state
        self.model = None  # roma_outdoor(...)
        self.W_out: Optional[int] = None
        self.H_out: Optional[int] = None

        # Images (stored in BGR at model output resolution)
        self.imgA_bgr: Optional[np.ndarray] = None
        self.imgB_bgr: Optional[np.ndarray] = None

        # Queries in A (pixels w.r.t. output resolution)
        self.queries_px_A: Optional[np.ndarray] = None  # (K,2) int/float

        # Raw RoMa outputs (for A->B half if symmetric)
        self.warp_ab: Optional[torch.Tensor] = None    # (H,W,4) => (xA,yA,xB,yB) in [-1,1]
        self.cert_ab: Optional[torch.Tensor] = None    # (H,W)    logits

        # Sampled results
        self.sampled_B_norm: Optional[torch.Tensor] = None  # (K,2) in [-1,1]
        self.sampled_cert: Optional[torch.Tensor] = None     # (K,)  in [0,1] after sigmoid

        # Flags
        self.has_run = False

    # ------------------------ lifecycle ------------------------

    def ensure_loaded(self) -> None:
        """Lazily construct the RoMa outdoor matcher and cache output resolution."""
        if self.model is not None:
            return
        from romatch import roma_outdoor  # local import to avoid hard dep at init

        self.model = roma_outdoor(
            device=self.device,
            coarse_res=self.coarse_res,
            upsample_res=(self.upsample_H, self.upsample_W),
        )
        H_out, W_out = self.model.get_output_resolution()
        self.H_out, self.W_out = int(H_out), int(W_out)

    def reset(self) -> None:
        self.imgA_bgr = None
        self.imgB_bgr = None
        self.queries_px_A = None
        self.warp_ab = None
        self.cert_ab = None
        self.sampled_B_norm = None
        self.sampled_cert = None
        self.has_run = False

    # ------------------------ configuration -------------------

    def set_images(self, imgA_bgr: np.ndarray, imgB_bgr: np.ndarray) -> None:
        """Set/copy images and resize them to model output resolution."""
        self.ensure_loaded()
        assert self.H_out is not None and self.W_out is not None
        if imgA_bgr is None or imgB_bgr is None:
            raise ValueError("Both images must be provided.")

        self.imgA_bgr = cv2.resize(imgA_bgr, (self.W_out, self.H_out), interpolation=cv2.INTER_AREA).copy()
        self.imgB_bgr = cv2.resize(imgB_bgr, (self.W_out, self.H_out), interpolation=cv2.INTER_AREA).copy()
        self.has_run = False

    def set_images_from_paths(self, pathA: str, pathB: str) -> None:
        A = cv2.imread(pathA, cv2.IMREAD_COLOR)
        B = cv2.imread(pathB, cv2.IMREAD_COLOR)
        if A is None or B is None:
            raise FileNotFoundError("Failed to read one or both image paths.")
        self.set_images(A, B)

    def set_queries(self, points_xy_px_in_A: List[Tuple[int, int]]) -> None:
        """Programmatically set query points in A (pixel coords wrt model output size)."""
        if not points_xy_px_in_A:
            self.queries_px_A = None
            return
        self.ensure_loaded()
        assert self.H_out is not None and self.W_out is not None
        pts = np.asarray(points_xy_px_in_A, dtype=np.float32)
        # Clamp to image bounds just in case
        pts[:, 0] = np.clip(pts[:, 0], 0, self.W_out - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, self.H_out - 1)
        self.queries_px_A = pts

    # ------------------------ run & sampling ------------------

    @torch.inference_mode()
    def run(self) -> None:
        """Run RoMa on the current image pair. Keeps only A->B half if symmetric."""
        self.ensure_loaded()
        if self.imgA_bgr is None or self.imgB_bgr is None:
            raise RuntimeError("Images not set. Call set_images(...) first.")

        # RoMa expects file paths; to keep everything in-memory, we can write temp files
        # or (if your local build supports arrays) adapt accordingly. Here: temp files.
        import tempfile
        with tempfile.TemporaryDirectory() as tmpd:
            pA = os.path.join(tmpd, "A.png"); cv2.imwrite(pA, self.imgA_bgr)
            pB = os.path.join(tmpd, "B.png"); cv2.imwrite(pB, self.imgB_bgr)
            warp, certainty = self.model.match(pA, pB, device=self.device)

        H_out, W_out = int(self.H_out), int(self.W_out)
        symmetric = (warp.shape[1] == 2 * W_out)
        if symmetric:
            warp_ab = warp[:, :W_out, :]            # (H,W,4)
            cert_ab = certainty[:, :W_out]          # (H,W)
        else:
            warp_ab = warp
            cert_ab = certainty

        # Cache as torch tensors on device
        self.warp_ab = torch.as_tensor(warp_ab, device=self.device, dtype=torch.float32)
        self.cert_ab = torch.as_tensor(cert_ab, device=self.device, dtype=torch.float32)
        self.has_run = True

    @torch.inference_mode()
    def sample_queries(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Given queries in A (pixels), sample predicted coords in B and their certainties.
        Returns (b_points_px, cert_probs) or (None, None) if queries are missing.
        """
        if self.queries_px_A is None or len(self.queries_px_A) == 0:
            return None, None
        if not self.has_run or self.warp_ab is None or self.cert_ab is None:
            raise RuntimeError("Call run() before sampling queries.")

        H, W = self.H_out, self.W_out
        assert H is not None and W is not None

        # Prepare sampling field (xB,yB) in [-1,1] as (1,2,H,W)
        field = self.warp_ab[..., 2:].permute(2, 0, 1).unsqueeze(0)  # (1,2,H,W)

        # Grid is (1,K,1,2) in normalized A-coordinates
        xA_norm = px_to_norm(self.queries_px_A, H, W).to(self.device)  # (K,2)
        grid = xA_norm.view(1, xA_norm.shape[0], 1, 2)

        b_coords = F.grid_sample(field, grid, align_corners=False, mode="bilinear")  # (1,2,K,1)
        b_coords = b_coords.squeeze(0).squeeze(-1).permute(1, 0)  # (K,2) in [-1,1]

        # Certainty map sampling and sigmoid to [0,1]
        cert_map = self.cert_ab.view(1, 1, H, W)
        cert_at_A = F.grid_sample(cert_map, grid, align_corners=False, mode="bilinear").squeeze()
        cert_at_A = torch.sigmoid(cert_at_A)  # (K,)

        # Optional filtering
        if self.certainty_threshold > 0.0:
            keep = (cert_at_A >= self.certainty_threshold).nonzero(as_tuple=False).view(-1)
            if keep.numel() == 0:
                self.sampled_B_norm = b_coords[:0]
                self.sampled_cert = cert_at_A[:0]
                return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)
            b_coords = b_coords[keep]
            cert_at_A = cert_at_A[keep]
            xA_norm = xA_norm[keep]

        self.sampled_B_norm = b_coords
        self.sampled_cert = cert_at_A

        # Convert to pixel coords in B for convenience
        b_px = norm_to_px(b_coords, H, W).detach().cpu().numpy().astype(np.int32)
        cert_np = cert_at_A.detach().cpu().numpy().astype(np.float32)
        return b_px, cert_np

    # ------------------------ visualization ------------------

    def draw_overlay_side_by_side(self) -> Optional[np.ndarray]:
        """
        Returns a side-by-side visualization (A|B) with queries and matched points
        plus connecting lines colored by certainty thresholding.
        """
        if self.imgA_bgr is None or self.imgB_bgr is None:
            return None
        if self.queries_px_A is None or self.sampled_B_norm is None or self.sampled_cert is None:
            return None

        H, W = self.H_out, self.W_out
        assert H is not None and W is not None

        a_px = np.asarray(self.queries_px_A, dtype=np.int32)
        b_px = norm_to_px(self.sampled_B_norm, H, W).detach().cpu().numpy().astype(np.int32)
        cert = self.sampled_cert.detach().cpu().numpy().astype(np.float32)

        visA = self.imgA_bgr.copy()
        visB = self.imgB_bgr.copy()

        for (x, y) in a_px:
            cv2.circle(visA, (int(x), int(y)), 4, (0, 255, 0), -1, lineType=cv2.LINE_AA)
        for (x, y) in b_px:
            cv2.circle(visB, (int(x), int(y)), 4, (255, 0, 0), -1, lineType=cv2.LINE_AA)

        concat = np.hstack([visA, visB])
        for (xa, ya), (xb, yb), c in zip(a_px, b_px, cert):
            col = (0, 255, 255) if c >= 0.7 else (128, 128, 128)
            print(f"Certainty: {c:.3f}, color: {col}")
            cv2.line(concat, (int(xa), int(ya)), (int(xb) + W, int(yb)), col, 1, lineType=cv2.LINE_AA)
        return concat

    # ------------------------ simple click UI -----------------

    def launch_click_ui_and_set_queries(self) -> bool:
        """
        Open a temporary OpenCV window on image A to collect clicks and set queries.
        Returns True if points were set, False otherwise.
        """
        if self.imgA_bgr is None:
            return False

        title = self.click_window_title_A
        ui = self.imgA_bgr.copy()
        cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(title, ui)

        pts: List[Tuple[int, int]] = []

        def _on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                pts.append((x, y))
                cv2.circle(ui, (x, y), 4, (0, 255, 0), -1, lineType=cv2.LINE_AA)
                cv2.imshow(title, ui)

        cv2.setMouseCallback(title, _on_mouse)

        while True:
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 10):  # Enter/Return
                break
            if k in (27, ord('q')):  # Esc or q => cancel
                cv2.destroyWindow(title)
                return False
        cv2.destroyWindow(title)

        if len(pts) == 0:
            return False
        self.set_queries(pts)
        return True, pts

    # ------------------------ convenience API ----------------

    def run_full(self) -> Dict[str, object]:
        """One-shot convenience: run model, sample queries, and build a viz.
        Returns a dict with keys: 'b_points_px', 'certainties', 'viz' (np.ndarray or None)."""
        self.run()
        b_pts, cert = self.sample_queries()
        viz = self.draw_overlay_side_by_side() if b_pts is not None else None
        return {
            'b_points_px': b_pts,
            'certainties': cert,
            'viz': viz,
        }

    # -------------------------- properties -------------------

    @property
    def output_size(self) -> Optional[Tuple[int, int]]:
        return (self.H_out, self.W_out) if (self.H_out and self.W_out) else None

    @property
    def has_model(self) -> bool:
        return self.model is not None
