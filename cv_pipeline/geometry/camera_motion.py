"""Estimate global camera movement with sparse optical flow to gap-fill homographies."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import Config
from ..io.stub_cache import StubCache

_MAX_CORNERS = 100
_QUALITY = 0.01
_MIN_DISTANCE = 30
_BLOCK_SIZE = 3
_LK_WIN = (21, 21)
_LK_LEVELS = 3
_MIN_TRACKED = 10
_RANSAC_THRESHOLD = 3.0


def _affine_to_homography(matrix: np.ndarray) -> np.ndarray:
    """Lift a 2x3 affine matrix to a 3x3 homography."""
    h = np.eye(3, dtype=np.float64)
    h[:2, :] = matrix
    return h


class CameraMotionEstimator:
    """Estimate per-frame global camera motion and refine missing homographies."""

    def __init__(self, config: Config, cache: StubCache | None = None) -> None:
        self.config = config
        self.cache = cache or StubCache(config.stubs_dir, enabled=config.features.cache)

    def estimate(self, source_video: Path | None = None) -> dict:
        """Compute the affine camera motion between consecutive frames."""
        import cv2
        import supervision as sv
        from tqdm import tqdm

        source = str(source_video or self.config.source_video)
        video_info = sv.VideoInfo.from_video_path(source)

        total = video_info.total_frames
        matrices = np.repeat(np.eye(3, dtype=np.float64)[None, :2, :], total, axis=0)
        valids = np.ones(total, dtype=bool)

        prev_gray = None
        prev_pts = None
        frame_generator = sv.get_video_frames_generator(source)
        for t, frame in enumerate(tqdm(frame_generator, total=total, desc="[pass1] camera")):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                prev_gray, prev_pts = gray, self._detect_features(cv2, gray)
                matrices[t] = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
                continue

            if prev_pts is None or len(prev_pts) < _MIN_TRACKED:
                prev_pts = self._detect_features(cv2, prev_gray)

            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_pts, None,
                winSize=_LK_WIN, maxLevel=_LK_LEVELS,
            )
            if curr_pts is None or status is None:
                valids[t] = False
            else:
                good = status.ravel() == 1
                p0 = prev_pts[good]
                p1 = curr_pts[good]
                if len(p0) >= _MIN_TRACKED:
                    affine, _ = cv2.estimateAffinePartial2D(
                        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_THRESHOLD
                    )
                    if affine is not None:
                        matrices[t] = affine.astype(np.float64)
                    else:
                        valids[t] = False
                else:
                    valids[t] = False
                prev_pts = self._detect_features(cv2, gray)

            prev_gray = gray

        return {
            "frame": np.arange(total, dtype=np.int32),
            "matrix": matrices,
            "valid": valids,
        }

    @staticmethod
    def _detect_features(cv2, gray) -> np.ndarray:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=_MAX_CORNERS,
            qualityLevel=_QUALITY,
            minDistance=_MIN_DISTANCE,
            blockSize=_BLOCK_SIZE,
        )
        return pts if pts is not None else np.empty((0, 1, 2), dtype=np.float32)

    def refine(self, pitch: dict, video_info=None) -> dict:
        """Fill invalid homography frames using optical-flow camera motion."""
        motion = self.cache.get_or_build(
            "camera_motion",
            self.estimate,
            key=self.config.cache_key("camera_motion"),
        )

        H = np.asarray(pitch["H"], dtype=np.float64).copy()
        valid = np.asarray(pitch["valid"], dtype=bool).copy()
        filled = np.zeros(valid.shape[0], dtype=bool)
        frames = np.asarray(pitch["frame"])

        matrices = np.asarray(motion["matrix"], dtype=np.float64)
        motion_valid = np.asarray(motion["valid"], dtype=bool)

        last_valid_h = None
        product = np.eye(3, dtype=np.float64)

        for pos, frame in enumerate(frames):
            if valid[pos]:
                last_valid_h = H[pos].copy()
                product = np.eye(3, dtype=np.float64)
                continue

            if last_valid_h is None:
                continue

            m_idx = int(frame)
            if m_idx < matrices.shape[0] and motion_valid[m_idx]:
                product = _affine_to_homography(matrices[m_idx]) @ product

            try:
                H[pos] = last_valid_h @ np.linalg.inv(product)
                valid[pos] = True
                filled[pos] = True
            except np.linalg.LinAlgError:
                continue

        out = {"frame": frames, "H": H, "valid": valid, "filled": filled}
        print(f"[pass2] camera motion filled {int(filled.sum())} homography frames")
        return out
