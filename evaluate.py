"""Inference and diagnostic comparisons for the star-tracking demonstration.

The independent Torch model is imported here. No labels, coordinate assignment,
or accuracy metrics are used.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy
import torch

import event_io
import tracking
from model import DirectionAgnosticTrailModel, TrailMatcher

TEMPORAL_FPS = 100.0
READOUT_FPS = 5.0
TEMPORAL_SCALES = (0.5, 1.0, 2.0, 4.0, 8.0)
ANGLE_STEP = 15
PROPOSAL_THRESHOLD = 0.35
SURFACE_SCALE = 0.003
SPATIAL_ACROSS = 0.5


def model_configuration() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return recording metadata and the orientation-bank configuration."""

    angles = tuple(float(value) for value in range(0, 180, ANGLE_STEP))
    config = {
        "temporal_scales": TEMPORAL_SCALES,
        "angle_groups": tuple(angles for _ in TEMPORAL_SCALES),
        "surface_scale": SURFACE_SCALE,
        "spatial_across": SPATIAL_ACROSS,
        "min_distance": 10,
        "max_detections": 16,
        "proposal_threshold": PROPOSAL_THRESHOLD,
    }
    return event_io.read_metadata(), config


def control_configuration() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the angle-specific configuration used for comparison."""

    config = {
        "temporal_scales": TEMPORAL_SCALES,
        "angle_groups": ((15,), (15,), (90,), (90,), (90,)),
        "surface_scale": SURFACE_SCALE,
        "spatial_across": SPATIAL_ACROSS,
        "threshold": 0.55,
        "min_distance": 10,
    }
    return event_io.read_metadata(), config


def _infer(
    model: TrailMatcher,
    start_s: float,
    end_s: float,
    device: torch.device,
    rate: float,
    readout: Callable[[torch.Tensor], torch.Tensor],
    include_temporal: bool,
) -> list[dict[str, Any]]:
    stride = round(rate / READOUT_FPS)
    if stride < 1 or abs(stride * READOUT_FPS - rate) > 1e-6:
        raise ValueError("rate must be an integer multiple of the readout rate")
    results = []
    state = None
    with torch.inference_mode():
        for index, frame in enumerate(
            event_io.segment_frames(
                int(start_s // 60),
                device,
                fps=rate,
                start_s=start_s,
                end_s=end_s + 1.0 / READOUT_FPS,
            )
        ):
            temporal, state = model.temporal_step(frame, state)
            time_s = start_s + (index + 1) / rate
            if (index + 1) % stride or time_s > end_s + 1e-6:
                continue
            rows = readout(temporal)
            result = {"proposals": rows.detach().cpu()}
            if include_temporal:
                result["temporal"] = temporal.detach().cpu()
            results.append(result)
    return results


def run_inference(
    start_s: float,
    end_s: float,
    shape: torch.Size,
    config: dict[str, Any],
    device: torch.device,
    rate: float = TEMPORAL_FPS,
    include_temporal: bool = False,
):
    """Return orientation-bank proposals, temporal fields, and track flow."""

    model_config = dict(config)
    threshold = model_config.pop("proposal_threshold", PROPOSAL_THRESHOLD)
    model = DirectionAgnosticTrailModel(shape, dt=1.0 / rate, **model_config).to(device)
    results = _infer(
        model,
        start_s,
        end_s,
        device,
        rate,
        lambda temporal: model.proposal_readout(temporal, threshold)[0],
        include_temporal,
    )
    tracker = tracking.FlowTracker(dt=1.0 / READOUT_FPS)
    for result in results:
        result["flow"] = tracker.update(result["proposals"])
    return results, tracker


def control_inference(
    start_s: float,
    end_s: float,
    shape: torch.Size,
    device: torch.device,
    rate: float = TEMPORAL_FPS,
    config: dict[str, Any] | None = None,
):
    """Run the angle-specific readout with the same tracking stage."""

    if config is None:
        _, config = control_configuration()
    model = TrailMatcher(shape, dt=1.0 / rate, **config).to(device)
    results = _infer(
        model,
        start_s,
        end_s,
        device,
        rate,
        lambda temporal: model.readout(temporal)[2],
        False,
    )
    tracker = tracking.FlowTracker(dt=1.0 / READOUT_FPS)
    for result in results:
        result["flow"] = tracker.update(result["proposals"])
    return results, tracker


def matched_count(a, b, tolerance: float = 1.0) -> int:
    """Maximum-cardinality coordinate matching within a pixel tolerance."""

    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    if hasattr(b, "detach"):
        b = b.detach().cpu().numpy()
    a = numpy.asarray(a)[:, :2]
    b = numpy.asarray(b)[:, :2]
    if not len(a) or not len(b):
        return 0
    distances = numpy.linalg.norm(a[:, None] - b[None, :], axis=2)
    adjacency = [
        numpy.flatnonzero(distances[i] < tolerance).tolist() for i in range(len(a))
    ]
    matches = {}

    def augment(i, seen):
        for j in adjacency[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matches or augment(matches[j], seen):
                matches[j] = i
                return True
        return False

    for i in range(len(a)):
        augment(i, set())
    return len(matches)


def summary(results, tracker, config) -> str:
    proposals = sum(len(result["proposals"]) for result in results)
    valid = sum(int(result["flow"]["valid"].sum()) for result in results)
    residual = sum(int(result["flow"]["residual_valid"].sum()) for result in results)
    center = results[-1]["flow"]["center"]
    lines = [
        f"temporal_scales: {config['temporal_scales']}",
        f"orientations_per_scale: {len(config['angle_groups'][0])}",
        f"proposal_threshold: {config.get('proposal_threshold', PROPOSAL_THRESHOLD)}",
        f"frames: {len(results)}",
        f"proposals: {proposals}",
        f"valid_track_links: {valid}",
        f"residual_valid_links: {residual}",
        f"active_persistent_tracks: {tracking.persistent_track_count(tracker)}",
        f"dominant_flow_px_per_s: {center.tolist()}",
    ]
    return "\n".join(lines) + "\n"


def comparison_report(results, tracker, config, control_results, control_tracker) -> str:
    """Compare coordinate coverage and persistence, not detection accuracy."""

    matched = sum(
        matched_count(result["proposals"], control["proposals"])
        for result, control in zip(results, control_results)
    )
    proposed = sum(len(result["proposals"]) for result in results)
    control_total = sum(len(result["proposals"]) for result in control_results)
    valid = sum(int(result["flow"]["valid"].sum()) for result in results)
    control_valid = sum(
        int(result["flow"]["valid"].sum()) for result in control_results
    )
    lines = [
        summary(results, tracker, config).rstrip(),
        "",
        f"control_proposals: {control_total}",
        f"control_coordinate_recall: {matched / control_total:.4f}",
        f"new_coordinate_fraction: {1 - matched / proposed:.4f}",
        f"control_valid_track_links: {control_valid}",
        f"new_valid_track_links: {valid}",
        f"control_active_persistent_tracks: {tracking.persistent_track_count(control_tracker)}",
        f"new_active_persistent_tracks: {tracking.persistent_track_count(tracker)}",
        "note: coordinate overlap and track persistence are diagnostics, not accuracy metrics",
    ]
    return "\n".join(lines) + "\n"
