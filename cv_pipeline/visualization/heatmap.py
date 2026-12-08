"""Render pitch occupancy heatmaps from metric (pitch-coordinate) tracks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import Config

_FALLBACK_LENGTH_CM = 10500.0
_FALLBACK_WIDTH_CM = 6800.0


class HeatmapVisualizer:
    """Produce position and occupancy heatmaps on a soccer pitch canvas."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.hcfg = config.heatmaps

    def _background(self) -> tuple[np.ndarray, float, float]:
        """Return ``(pitch_image, pitch_length_cm, pitch_width_cm)``."""
        pitch_config = None
        try:
            from sports.configs.soccer import SoccerPitchConfiguration

            pitch_config = SoccerPitchConfiguration()
        except Exception:
            pitch_config = None

        length = float(getattr(pitch_config, "length", _FALLBACK_LENGTH_CM))
        width = float(getattr(pitch_config, "width", _FALLBACK_WIDTH_CM))

        if pitch_config is not None:
            try:
                from sports.annotators.soccer import draw_pitch

                image = draw_pitch(
                    config=pitch_config, padding=self.hcfg.padding, scale=self.hcfg.scale
                )
                return image, length, width
            except Exception:
                pass

        w = int(length * self.hcfg.scale) + 2 * self.hcfg.padding
        h = int(width * self.hcfg.scale) + 2 * self.hcfg.padding
        image = np.full((h, w, 3), (30, 110, 30), dtype=np.uint8)
        p = self.hcfg.padding
        cv2.rectangle(image, (p, p), (w - 1 - p, h - 1 - p), (255, 255, 255), 2)
        return image, length, width

    def _density(self, points: np.ndarray, shape: tuple) -> np.ndarray:
        """Bin metric ``(N, 2)`` points onto an image-shaped accumulator."""
        h, w = shape[0], shape[1]
        accumulator = np.zeros((h, w), dtype=np.float32)

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] == 0:
            return accumulator
        pts = pts[~np.isnan(pts).any(axis=1)]
        if pts.shape[0] == 0:
            return accumulator

        xi = np.round(pts[:, 0] * self.hcfg.scale + self.hcfg.padding).astype(int)
        yi = np.round(pts[:, 1] * self.hcfg.scale + self.hcfg.padding).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        np.add.at(accumulator, (yi[ok], xi[ok]), 1.0)
        return accumulator

    def _render(self, background: np.ndarray, density: np.ndarray) -> np.ndarray:
        if density.max() <= 0:
            return background.copy()

        normalized = density / density.max()
        if self.hcfg.blur_sigma > 0:
            normalized = cv2.GaussianBlur(normalized, (0, 0), self.hcfg.blur_sigma)

        colormap = getattr(cv2, f"COLORMAP_{self.hcfg.colormap}", cv2.COLORMAP_JET)
        colored = cv2.applyColorMap((np.clip(normalized, 0, 1) * 255).astype(np.uint8), colormap)

        alpha = (normalized * self.hcfg.opacity)[..., None]
        blended = background.astype(np.float64) * (1.0 - alpha) + colored.astype(np.float64) * alpha
        return blended.astype(np.uint8)

    def run(
        self,
        players_stub: dict,
        players_metric: np.ndarray,
        ball_metric: np.ndarray,
    ) -> dict:
        """Write all heatmaps and return ``{name: path}``."""
        out_dir: Path = (
            Path(self.hcfg.output_dir)
            if self.hcfg.output_dir
            else self.config.target_video.parent / "heatmaps"
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        background, _, _ = self._background()
        shape = background.shape

        team_id = np.asarray(players_stub["team_id"])
        class_id = np.asarray(players_stub["class_id"])
        tracker_id = np.asarray(players_stub["tracker_id"])
        classes = self.config.classes

        written: dict[str, Path] = {}

        def _write(name: str, points: np.ndarray) -> None:
            image = self._render(background, self._density(points, shape))
            path = out_dir / f"{name}.png"
            cv2.imwrite(str(path), image)
            written[name] = path

        _write("team_a", players_metric[team_id == 0])
        _write("team_b", players_metric[team_id == 1])
        _write("all_players", players_metric[team_id >= 0])
        _write("goalkeeper", players_metric[class_id == classes.goalkeeper])
        _write("ball", np.asarray(ball_metric).reshape(-1, 2))

        player_mask = np.isin(class_id, [classes.player, classes.goalkeeper])
        available = np.unique(tracker_id[player_mask])
        selected = (
            np.asarray(self.hcfg.per_player_ids)
            if self.hcfg.per_player_ids
            else available
        )
        for tid in selected:
            _write(f"player_{int(tid)}", players_metric[player_mask & (tracker_id == tid)])

        print(f"[pass2] wrote {len(written)} heatmap PNGs -> {out_dir}")
        return written
