"""
CoTracker point tracker — wraps CoTrackerSession and implements
FeatureMatcherInterface.

For streaming use (ingest_frame, draw_overlays, interactive queries)
use CoTrackerSession directly from perception.feature_matching.cotracker_session.
"""
from typing import Any, List, Optional, Tuple

import numpy as np

from perception.base import FeatureMatcherInterface


class CoTrackerMatcher(FeatureMatcherInterface):
    """
    Two-frame point tracker backed by CoTracker.

    Tracks a set of query points from img0 into img1.
    Queries must be set via set_queries() before calling match().

    match(img0, img1) returns float32 [N, 4]: (x0, y0, x1, y1).
    """

    def __init__(self, device: Optional[str] = None) -> None:
        from perception.feature_matching.cotracker_session import CoTrackerSession
        self._session = CoTrackerSession(device=device)
        self._queries: Optional[List[Tuple[int, int]]] = None

    def set_queries(self, points_xy: List[Tuple[int, int]]) -> None:
        """Set query points (pixel coords in the first/reference frame)."""
        self._queries = list(points_xy)

    def match(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Track query points from img0 into img1.

        Returns float32 [N, 4]: (x0, y0, x1, y1).
        Raises RuntimeError if no queries have been set.
        """
        if not self._queries:
            raise RuntimeError("No query points set. Call set_queries() first.")

        self._session.ensure_loaded()
        self._session.reset()
        self._session.set_queries(self._queries, t=0)
        self._session.ingest_frame(img0)
        self._session.ingest_frame(img1)

        # CoTrackerSession stores latest track positions in pred_tracks
        tracks = self._session.pred_tracks  # (1, T, N, 2) in pixel coords
        if tracks is None or tracks.shape[1] < 2:
            return np.zeros((len(self._queries), 4), dtype=np.float32)

        pts0 = tracks[0, 0].cpu().numpy()   # (N, 2)  frame 0
        pts1 = tracks[0, 1].cpu().numpy()   # (N, 2)  frame 1
        return np.concatenate([pts0, pts1], axis=1).astype(np.float32)
