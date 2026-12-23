"""Independent PyTorch/Norse spatio-temporal receptive-field models.

The default demonstration selects the strongest oriented spatial response at
 each pixel, then extracts local maxima. The angle-specific readout remains
available as a small comparison model. This module has no project I/O, Faery,
NumPy, h5py, or PIL dependencies.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import torch
from norse.torch import TemporalReceptiveField
from norse.torch.functional.receptive_field import (
    spatial_receptive_fields_with_derivatives,
)
from norse.torch.functional.scale_space import exponential_tau_mem_inv
from torch.nn import functional as F

THRESHOLD = 0.55
MIN_DISTANCE = 10
RADIUS = 2
MAX_DETECTIONS = 16


def normalize_surface(
    surface: torch.Tensor, scale: Optional[float] = None
) -> torch.Tensor:
    scale_tensor = (
        surface.amax().clamp_min(1e-6)
        if scale is None
        else torch.as_tensor(scale, device=surface.device, dtype=surface.dtype)
    )
    return (surface / scale_tensor).clamp(0, 1)


def oriented_kernels(
    angles_degrees: Sequence[float],
    along: float = 4.0,
    across: float = 1.0,
    radius: int = 6,
) -> torch.Tensor:
    """Build zero-sum oriented center-surround kernels using Norse."""

    if not angles_degrees or along <= 0 or across <= 0 or radius <= 0:
        raise ValueError("invalid oriented-kernel parameters")

    angles = torch.deg2rad(torch.as_tensor(angles_degrees, dtype=torch.float32))
    parameters = torch.zeros((len(angles), 2, 7), dtype=torch.float32)
    parameters[:, :, 0] = torch.tensor(
        [along * across, 3 * along * across], dtype=torch.float32
    )
    parameters[:, :, 1] = angles[:, None]
    parameters[:, :, 2] = torch.tensor(
        [math.sqrt(along / across), math.sqrt(along / (3 * across))],
        dtype=torch.float32,
    )
    fields = spatial_receptive_fields_with_derivatives(
        parameters.reshape(-1, 7), size=2 * radius + 1, domain=radius
    )
    fields = fields.reshape(len(angles), 2, 2 * radius + 1, 2 * radius + 1)
    kernels = fields[:, 0] - fields[:, 1]
    kernels = kernels - kernels.mean(dim=(1, 2), keepdim=True)
    return kernels.unsqueeze(1)


def centroid_rows(
    score: torch.Tensor,
    angles: torch.Tensor,
    threshold: float = THRESHOLD,
    min_distance: int = MIN_DISTANCE,
    radius: int = RADIUS,
    max_detections: int = MAX_DETECTIONS,
) -> torch.Tensor:
    """Extract centroids from oriented ridges using perpendicular suppression."""

    logits = torch.logit(score.clamp(1e-6, 1 - 1e-6))
    probabilities = torch.sigmoid(logits)
    threshold_logit = math.log(threshold) - math.log1p(-threshold)
    eligible = logits > threshold_logit
    if angles.shape != logits.shape:
        raise ValueError("angles must have the same shape as score")
    padded = F.pad(logits, (1, 1, 1, 1), value=-torch.inf)
    height, width = logits.shape
    dx = torch.round(-torch.sin(angles)).long()
    dy = torch.round(torch.cos(angles)).long()
    ys = torch.arange(height, device=score.device)[:, None]
    xs = torch.arange(width, device=score.device)[None, :]
    neighbors = []
    for sign in (-1, 1):
        yy, xx = ys + sign * dy, xs + sign * dx
        valid = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
        neighbor = padded[(yy + 1).clamp(0, height + 1), (xx + 1).clamp(0, width + 1)]
        neighbors.append(torch.where(valid, neighbor, -torch.inf))
    first, second = neighbors
    candidates = torch.nonzero(
        eligible
        & (logits >= first)
        & (logits >= second)
        & ((logits > first) | (logits > second))
    )
    selected = []
    selected_xy = []
    if len(candidates) and max_detections:
        order = torch.argsort(
            logits[candidates[:, 0], candidates[:, 1]], descending=True, stable=True
        )
        for candidate_order in order:
            candidate = candidates[int(candidate_order)]
            y, x = int(candidate[0]), int(candidate[1])
            if min_distance > 0 and any(
                (x - px) ** 2 + (y - py) ** 2 < min_distance**2
                for px, py in selected_xy
            ):
                continue
            x0, x1 = max(0, x - radius), min(width, x + radius + 1)
            y0, y1 = max(0, y - radius), min(height, y + radius + 1)
            window = logits[y0:y1, x0:x1]
            mask = eligible[y0:y1, x0:x1]
            weights = torch.softmax(
                window.masked_fill(~mask, -torch.inf).reshape(-1), dim=0
            ).reshape(window.shape)
            weight_sum = weights.sum()
            if not bool(torch.isfinite(weights).all()) or float(weight_sum) <= 0:
                weights = torch.zeros_like(window)
                weights[y - y0, x - x0] = 1
                weight_sum = weights.sum()
            ys_window = torch.arange(y0, y1, device=score.device, dtype=score.dtype)[
                :, None
            ]
            xs_window = torch.arange(x0, x1, device=score.device, dtype=score.dtype)[
                None, :
            ]
            selected.append(
                torch.stack(
                    (
                        (weights * xs_window).sum() / weight_sum,
                        (weights * ys_window).sum() / weight_sum,
                        probabilities[y, x],
                    )
                )
            )
            selected_xy.append((x, y))
            if len(selected) >= max_detections:
                break
    return torch.stack(selected) if selected else score.new_empty((0, 3))


def local_proposals(
    score: torch.Tensor,
    threshold: float,
    min_distance: int = 10,
    max_detections: int = 16,
    radius: int = 2,
) -> torch.Tensor:
    """Return subpixel local maxima with greedy spatial suppression."""

    height, width = score.shape
    maxima = F.max_pool2d(score[None, None], 3, stride=1, padding=1)[0, 0]
    candidates = torch.nonzero((score >= threshold) & (score == maxima) & (score > 0))
    if not len(candidates):
        return score.new_empty((0, 3))
    order = torch.argsort(
        score[candidates[:, 0], candidates[:, 1]], descending=True, stable=True
    )
    selected = []
    selected_xy = []
    for candidate_order in order:
        y, x = map(int, candidates[int(candidate_order)])
        if any(
            (x - px) ** 2 + (y - py) ** 2 < min_distance**2 for px, py in selected_xy
        ):
            continue
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        window = score[y0:y1, x0:x1].clamp_min(0) ** 2
        ys = torch.arange(y0, y1, device=score.device, dtype=score.dtype)[:, None]
        xs = torch.arange(x0, x1, device=score.device, dtype=score.dtype)[None, :]
        total = window.sum()
        if float(total) <= 0:
            continue
        cx = float((window * xs).sum() / total)
        cy = float((window * ys).sum() / total)
        selected.append(score.new_tensor([cx, cy, score[y, x]]))
        selected_xy.append((x, y))
        if len(selected) >= max_detections:
            break
    return torch.stack(selected) if selected else score.new_empty((0, 3))


def adjacent_bandpass(temporal: torch.Tensor) -> torch.Tensor:
    """Return signed fast-minus-slow differences between adjacent time scales."""

    if len(temporal) < 2:
        return temporal.new_empty((0, *temporal.shape[-2:]))
    return temporal[:-1] - temporal[1:]


def soft_polarity_gate(values: torch.Tensor, alpha: float) -> torch.Tensor:
    """Attenuate adjacent-scale disagreement independently for each polarity.

    This optional noise filter is available for extensions; the default demo
    readout does not use it. ``alpha=0`` is the identity low-pass mean.
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if len(values) < 2 or alpha == 0:
        return values.mean(dim=1)
    fast, slow = values[:-1], values[1:]
    relative = (fast - slow).abs() / (fast + slow).clamp_min(1e-6)
    relative = torch.cat((relative, relative[-1:]), dim=0)
    return (values * (1 - alpha * relative)).mean(dim=1)


class TrailMatcher(torch.nn.Module):
    """Temporal receptive fields followed by oriented spatial filtering."""

    def __init__(
        self,
        shape: torch.Size,
        dt: float,
        temporal_scales: Sequence[float],
        angle_groups: Sequence[Sequence[float]],
        surface_scale: Optional[float] = 0.003,
        threshold: float = THRESHOLD,
        min_distance: int = MIN_DISTANCE,
        radius: int = RADIUS,
        max_detections: int = MAX_DETECTIONS,
        temperature: float = 0.1,
        spatial_along: float = 4.0,
        spatial_across: float = 0.5,
        kernel_radius: int = 6,
    ) -> None:
        super().__init__()
        shape = torch.Size(shape)
        self.temporal_scales = tuple(float(value) for value in temporal_scales)
        groups = tuple(tuple(float(value) for value in group) for group in angle_groups)
        if (
            len(shape) != 3
            or dt <= 0
            or not self.temporal_scales
            or len(groups) != len(self.temporal_scales)
            or any(not group for group in groups)
            or temperature <= 0
        ):
            raise ValueError("invalid TrailMatcher parameters")
        self.shape = shape
        self.surface_scale = surface_scale
        self.threshold = threshold
        self.min_distance = min_distance
        self.radius = radius
        self.max_detections = max_detections
        self.temperature = temperature
        self.kernel_radius = kernel_radius
        mu = torch.as_tensor(self.temporal_scales, dtype=torch.float32)
        constants = exponential_tau_mem_inv(mu, dt).reshape(-1, 1, 1, 1)
        constants = constants.expand(-1, shape[0], 1, 1)
        self.rf = TemporalReceptiveField(
            shape,
            n_scales=len(self.temporal_scales),
            time_constants=constants,
            dt=dt,
        )
        channel_angles = []
        for index, group in enumerate(groups):
            kernels = oriented_kernels(
                group, spatial_along, spatial_across, kernel_radius
            )
            self.register_buffer(f"kernel_group_{index}", kernels)
            channel_angles.extend(group)
        self.register_buffer(
            "channel_angles",
            torch.tensor([math.radians(value) for value in channel_angles]),
        )

    def temporal_step(self, frame: torch.Tensor, state: Any = None):
        """Advance temporal state without spatial convolution or readout."""

        if frame.shape != self.shape or not frame.is_floating_point():
            raise ValueError(f"expected floating frame with shape {self.shape}")
        values, new_state = self.rf(frame, state)
        return values.mean(dim=1), new_state

    def spatial_response(self, temporal: torch.Tensor) -> torch.Tensor:
        groups = []
        for index in range(len(self.temporal_scales)):
            groups.append(
                F.conv2d(
                    temporal[index : index + 1].unsqueeze(0),
                    getattr(self, f"kernel_group_{index}"),
                    padding=self.kernel_radius,
                ).squeeze(0)
            )
        return F.relu(torch.cat(groups, dim=0))

    def select_response(self, response: torch.Tensor):
        logits = response / response.amax().clamp_min(1e-6)
        weights = torch.softmax(logits / self.temperature, dim=0)
        return (weights * response).sum(dim=0), weights.argmax(dim=0)

    def readout(self, temporal: torch.Tensor):
        """Angle-specific ridge readout used for comparison."""

        surface, selected = self.select_response(self.spatial_response(temporal))
        score = normalize_surface(surface, self.surface_scale)
        centroids = centroid_rows(
            score,
            self.channel_angles[selected],
            self.threshold,
            self.min_distance,
            self.radius,
            self.max_detections,
        )
        return surface, score, centroids, selected

    def forward(self, frame: torch.Tensor, state: Any = None):
        temporal, new_state = self.temporal_step(frame, state)
        return self.readout(temporal), new_state


class DirectionAgnosticTrailModel(TrailMatcher):
    """Select the strongest orientation independently at every pixel."""

    def proposal_readout(self, temporal: torch.Tensor, threshold: float):
        response = self.spatial_response(temporal)
        surface, selected = response.amax(dim=0), response.argmax(dim=0)
        score = normalize_surface(surface, self.surface_scale)
        rows = local_proposals(
            score,
            threshold,
            min_distance=self.min_distance,
            max_detections=self.max_detections,
            radius=self.radius,
        )
        return rows, selected
