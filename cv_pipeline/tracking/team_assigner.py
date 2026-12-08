"""Team assignment (Pass-1 producer using SigLIP + UMAP + KMeans)."""

from __future__ import annotations

import hashlib
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config
from ..geometry.homography import bottom_center_from_boxes
from ..io.stub_cache import StubCache
from .base import load_inference_model


def resolve_goalkeepers_team_id(
    players_xy: np.ndarray,
    players_team_id: np.ndarray,
    goalkeepers_xy: np.ndarray,
) -> np.ndarray:
    """Assign each goalkeeper to the nearer team centroid."""
    if goalkeepers_xy.shape[0] == 0:
        return np.asarray([], dtype=np.int32)

    teams = np.unique(players_team_id[players_team_id >= 0])
    if teams.size == 0:
        return np.full(goalkeepers_xy.shape[0], -1, dtype=np.int32)

    centroids = {t: players_xy[players_team_id == t].mean(axis=0) for t in teams}

    gk_team = []
    for gk_xy in goalkeepers_xy:
        best_team, best_dist = -1, np.inf
        for t, centroid in centroids.items():
            dist = np.linalg.norm(gk_xy - centroid)
            if dist < best_dist:
                best_team, best_dist = int(t), dist
        gk_team.append(best_team)
    return np.asarray(gk_team, dtype=np.int32)


class TeamAssigner:
    """Fit and apply the SigLIP/KMeans team classifier."""

    def __init__(self, config: Config, cache: Optional[StubCache] = None) -> None:
        self.config = config
        self.cache = cache or StubCache(config.stubs_dir, enabled=config.features.cache)
        self._classifier = None

    def _classifier_path(self) -> Path:
        key = self.config.cache_key(self.config.detection.player_model_id)
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
        return self.cache.stubs_dir / f"team_classifier__{digest}.pkl"

    def fit(
        self,
        source_video: Optional[Path] = None,
        stride: int = 30,
        force: bool = False,
        players_stub: Optional[dict] = None,
    ):
        """Collect player crops and fit ``TeamClassifier`` (cached as pickle)."""
        import supervision as sv
        from sports.common.team import TeamClassifier
        from tqdm import tqdm

        path = self._classifier_path()
        if self.cache.enabled and path.exists() and not force:
            print(f"[cache] loading team classifier '{path.name}'")
            with open(path, "rb") as fh:
                self._classifier = pickle.load(fh)
            return self._classifier

        source = str(source_video or self.config.source_video)
        crops = []

        if players_stub is not None:
            frame_arr = np.asarray(players_stub["frame"])
            class_arr = np.asarray(players_stub["class_id"])
            rows_by_frame: dict[int, list[int]] = defaultdict(list)
            for row, f in enumerate(frame_arr):
                if int(f) % stride == 0 and class_arr[row] == self.config.classes.player:
                    rows_by_frame[int(f)].append(row)

            needed_frames = set(rows_by_frame.keys())
            frame_generator = sv.get_video_frames_generator(source_path=source, stride=stride)
            for idx, frame in enumerate(tqdm(frame_generator, desc="[pass1] team crops (stub)")):
                f_idx = idx * stride
                if f_idx not in needed_frames:
                    continue
                for r in rows_by_frame[f_idx]:
                    box = np.array([
                        players_stub["x1"][r],
                        players_stub["y1"][r],
                        players_stub["x2"][r],
                        players_stub["y2"][r],
                    ])
                    crops.append(sv.crop_image(frame, box))
        else:
            model = load_inference_model(
                self.config.detection.player_model_id,
                self.config.roboflow_api_key,
            )
            frame_generator = sv.get_video_frames_generator(source_path=source, stride=stride)
            for frame in tqdm(frame_generator, desc="[pass1] team crops"):
                result = model.infer(frame, confidence=self.config.detection.confidence)[0]
                detections = sv.Detections.from_inference(result)
                players = detections[detections.class_id == self.config.classes.player]
                crops += [sv.crop_image(frame, xyxy) for xyxy in players.xyxy]

        print(f"[pass1] fitting team classifier on {len(crops)} crops")
        classifier = TeamClassifier(device=self.config.device)
        classifier.fit(crops)
        self._classifier = classifier

        if self.cache.enabled:
            with open(path, "wb") as fh:
                pickle.dump(classifier, fh)
            print(f"[cache] saved team classifier -> {path.name}")
        return classifier

    def assign(self, source_video: Optional[Path], players_stub: dict) -> dict:
        """Return ``players_stub`` with a ``team_id`` column added."""
        import supervision as sv
        from tqdm import tqdm

        if self._classifier is None:
            self.fit(source_video)

        source = str(source_video or self.config.source_video)
        video_info = sv.VideoInfo.from_video_path(source)
        classes = self.config.classes

        frame_arr = np.asarray(players_stub["frame"])
        class_arr = np.asarray(players_stub["class_id"])
        team_id = np.full(frame_arr.shape[0], -1, dtype=np.int32)

        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row, f in enumerate(frame_arr):
            rows_by_frame[int(f)].append(row)

        frame_generator = sv.get_video_frames_generator(source)
        for frame_index, frame in enumerate(
            tqdm(frame_generator, total=video_info.total_frames, desc="[pass1] teams")
        ):
            rows = rows_by_frame.get(frame_index)
            if not rows:
                continue

            rows_arr = np.asarray(rows)
            boxes = np.stack(
                [
                    players_stub["x1"][rows_arr],
                    players_stub["y1"][rows_arr],
                    players_stub["x2"][rows_arr],
                    players_stub["y2"][rows_arr],
                ],
                axis=1,
            )
            crops = [sv.crop_image(frame, box) for box in boxes]

            player_mask = class_arr[rows_arr] == classes.player
            gk_mask = class_arr[rows_arr] == classes.goalkeeper

            if player_mask.any():
                crops_players = [c for c, m in zip(crops, player_mask) if m]
                preds = self._classifier.predict(crops_players)
                team_id[rows_arr[player_mask]] = np.asarray(preds, dtype=np.int32)

            if gk_mask.any():
                players_xy = bottom_center_from_boxes(boxes[player_mask])
                gk_xy = bottom_center_from_boxes(boxes[gk_mask])
                team_id[rows_arr[gk_mask]] = resolve_goalkeepers_team_id(
                    players_xy, team_id[rows_arr[player_mask]], gk_xy
                )

        out = dict(players_stub)
        out["team_id"] = team_id
        return out

    def assign_fast(
        self,
        source_video: Optional[Path],
        players_stub: dict,
        max_samples_per_track: int = 8,
    ) -> dict:
        """Assign ``team_id`` by majority-voting sampled crops per ``tracker_id``."""
        import supervision as sv
        from tqdm import tqdm

        if self._classifier is None:
            self.fit(source_video, players_stub=players_stub)

        source = str(source_video or self.config.source_video)
        classes = self.config.classes

        frame_arr = np.asarray(players_stub["frame"], dtype=np.int32)
        tid_arr = np.asarray(players_stub["tracker_id"], dtype=np.int32)
        class_arr = np.asarray(players_stub["class_id"], dtype=np.int32)
        team_id = np.full(frame_arr.shape[0], -1, dtype=np.int32)

        rows_by_tid: dict[int, list[int]] = defaultdict(list)
        for row in np.where(class_arr == classes.player)[0]:
            rows_by_tid[int(tid_arr[row])].append(int(row))

        sampled_rows_by_frame: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for tid, rows in rows_by_tid.items():
            rows.sort(key=lambda r: int(frame_arr[r]))
            if len(rows) > max_samples_per_track:
                pick = np.linspace(0, len(rows) - 1, max_samples_per_track, dtype=int)
                chosen = [rows[i] for i in pick]
            else:
                chosen = rows
            for r in chosen:
                sampled_rows_by_frame[int(frame_arr[r])].append((tid, r))

        crops = []
        crop_tids = []
        if sampled_rows_by_frame:
            max_needed = max(sampled_rows_by_frame.keys())
            frame_generator = sv.get_video_frames_generator(source)
            for frame_index, frame in enumerate(
                tqdm(frame_generator, total=max_needed + 1, desc="[pass1] fast team crops")
            ):
                if frame_index > max_needed:
                    break
                items = sampled_rows_by_frame.get(frame_index)
                if not items:
                    continue
                for tid, r in items:
                    box = np.array([
                        players_stub["x1"][r],
                        players_stub["y1"][r],
                        players_stub["x2"][r],
                        players_stub["y2"][r],
                    ])
                    crops.append(sv.crop_image(frame, box))
                    crop_tids.append(tid)

        if crops:
            preds = self._classifier.predict(crops)
            votes: dict[int, list[int]] = defaultdict(list)
            for tid, pred in zip(crop_tids, preds):
                votes[tid].append(int(pred))
            tid_to_team = {tid: int(np.bincount(v).argmax()) for tid, v in votes.items()}
            for tid, rows in rows_by_tid.items():
                if tid in tid_to_team:
                    team_id[rows] = tid_to_team[tid]

        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row, f in enumerate(frame_arr):
            rows_by_frame[int(f)].append(row)

        boxes_all = np.stack(
            [
                players_stub["x1"],
                players_stub["y1"],
                players_stub["x2"],
                players_stub["y2"],
            ],
            axis=1,
        )
        for _, rows in rows_by_frame.items():
            r_arr = np.asarray(rows)
            gk_mask = class_arr[r_arr] == classes.goalkeeper
            if not gk_mask.any():
                continue
            p_mask = class_arr[r_arr] == classes.player
            players_xy = (
                bottom_center_from_boxes(boxes_all[r_arr[p_mask]])
                if p_mask.any()
                else np.empty((0, 2))
            )
            gk_xy = bottom_center_from_boxes(boxes_all[r_arr[gk_mask]])
            team_id[r_arr[gk_mask]] = resolve_goalkeepers_team_id(
                players_xy, team_id[r_arr[p_mask]], gk_xy
            )

        out = dict(players_stub)
        out["team_id"] = team_id
        return out
