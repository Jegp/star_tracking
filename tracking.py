"""Sparse persistent tracks and robust dominant-flow estimation.

This module has no project I/O or label dependencies. It links candidate
centroids over time, fits subpixel velocities, and estimates the motion shared
by persistent tracks.
"""

from __future__ import annotations

import numpy as np


class FlowTracker:
    """Link candidate centroids and estimate flow plus residual motion."""

    def __init__(
        self,
        dt: float = 0.2,
        gate: float = 3.0,
        window: int = 6,
        median_history: int = 5,
        min_history: int = 3,
        max_fit_error: float = 1.0,
        max_speed: float = 30.0,
    ) -> None:
        if (
            dt <= 0
            or gate <= 0
            or window < 3
            or median_history < 1
            or min_history < 1
            or max_fit_error <= 0
            or max_speed <= 0
        ):
            raise ValueError("invalid flow-tracker parameters")
        self.dt = float(dt)
        self.gate = float(gate)
        self.window = int(window)
        self.median_history = int(median_history)
        self.min_history = int(min_history)
        self.max_fit_error = float(max_fit_error)
        self.max_speed = float(max_speed)
        self.tracks = []
        self.history = []
        self.frame_index = 0

    @staticmethod
    def _points(points) -> np.ndarray:
        if hasattr(points, "detach"):
            points = points.detach().cpu().numpy()
        array = np.asarray(points, dtype=np.float64)
        if not array.size:
            return np.empty((0, 2), dtype=np.float64)
        if array.ndim != 2 or array.shape[1] < 2:
            raise ValueError("points must have shape (N, 2) or (N, 3)")
        return array[:, :2]

    def _fit(self, track, frame_index: int):
        positions = track["positions"]
        times = np.array([(frame - frame_index) * self.dt for frame, _, _ in positions])
        points = np.array([[x, y] for _, x, y in positions])
        design = np.stack((times, np.ones_like(times)), axis=1)
        coefficients = np.linalg.lstsq(design, points, rcond=None)[0]
        fitted = design @ coefficients
        error = float(np.sqrt(np.mean(np.sum((points - fitted) ** 2, axis=1))))
        return coefficients[0], error

    def update(self, points):
        """Add one frame of `(x, y)` or `(x, y, score)` candidates."""

        points = self._points(points)
        frame_index = self.frame_index
        active = [track for track in self.tracks if track["missed"] <= 1]
        pairs = []
        for track_index, track in enumerate(active):
            last_frame, last_x, last_y = track["positions"][-1]
            elapsed = (frame_index - last_frame) * self.dt
            prediction = np.array([last_x, last_y]) + track["velocity"] * elapsed
            for row_index, point in enumerate(points):
                distance = float(np.linalg.norm(prediction - point))
                if distance < self.gate:
                    pairs.append((distance, track_index, row_index))

        assigned_tracks = set()
        assigned_rows = set()
        assignments = {}
        for _, track_index, row_index in sorted(pairs):
            if track_index in assigned_tracks or row_index in assigned_rows:
                continue
            assigned_tracks.add(track_index)
            assigned_rows.add(row_index)
            assignments[row_index] = active[track_index]

        for track in self.tracks:
            track["missed"] += 1

        count = len(points)
        velocities = np.zeros((count, 2), dtype=np.float64)
        valid = np.zeros(count, dtype=bool)
        paths = []
        for row_index, point in enumerate(points):
            track = assignments.get(row_index)
            if track is None:
                track = {
                    "positions": [],
                    "velocity": np.zeros(2, dtype=np.float64),
                    "missed": 0,
                }
                self.tracks.append(track)
            track["positions"].append((frame_index, *point))
            track["positions"] = track["positions"][-self.window :]
            track["missed"] = 0

            if len(track["positions"]) >= 3:
                velocity, error = self._fit(track, frame_index)
                track["velocity"] = velocity
            else:
                velocity = track["velocity"]
                error = np.inf
            speed = float(np.linalg.norm(velocity))
            velocities[row_index] = velocity
            valid[row_index] = (
                len(track["positions"]) >= 3
                and error <= self.max_fit_error
                and speed <= self.max_speed
                and np.isfinite(velocity).all()
            )
            paths.append(np.array([[x, y] for _, x, y in track["positions"]]))

        self.tracks = [track for track in self.tracks if track["missed"] <= 2]
        if valid.sum() >= 3:
            self.history.append(np.median(velocities[valid], axis=0))
            self.history = self.history[-self.median_history :]
        center = (
            np.median(np.stack(self.history), axis=0)
            if self.history
            else np.zeros(2, dtype=np.float64)
        )
        center_valid = len(self.history) >= self.min_history
        residual = velocities - center
        self.frame_index = frame_index + 1
        return {
            "points": points,
            "flow": velocities,
            "residual": residual,
            "valid": valid,
            "residual_valid": valid & center_valid,
            "center": center,
            "paths": paths,
        }


def persistent_track_count(tracker: FlowTracker) -> int:
    """Count active tracks with a valid linear velocity fit."""

    count = 0
    frame_index = tracker.frame_index - 1
    for track in tracker.tracks:
        if len(track["positions"]) < 3:
            continue
        velocity, error = tracker._fit(track, frame_index)
        speed = float(np.linalg.norm(velocity))
        if (
            error <= tracker.max_fit_error
            and speed <= tracker.max_speed
            and np.isfinite(velocity).all()
        ):
            count += 1
    return count
