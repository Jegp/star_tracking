"""Event I/O and noise filters for the Falcon Neuro demo.

Run this file to regenerate the filtered NumPy event input. The model and
visualization modules import these functions without running the CLI.
"""

from __future__ import annotations

import argparse
import collections
import math
import pathlib
from typing import Any, Optional

import h5py
import numpy
import torch

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "falcon-neuro"
H5_PATH = DATA / "extracted" / "Ram Stars.h5"
FILTERED_PATH = DATA / "analysis" / "ram_stars_filtered.npy"
DTYPE = numpy.dtype([("t", "=u8"), ("x", "=u2"), ("y", "=u2"), (("p", "on"), "?")])


def _attr(attributes: Any, name: str, default: Any = None) -> Any:
    value = attributes.get(name, default)
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, numpy.ndarray) and value.size == 1:
        return value.item()
    if isinstance(value, numpy.generic):
        return value.item()
    return value


def _dataset(h5: Any):
    if "FalconNeuro" not in h5:
        raise ValueError("HDF5 file has no FalconNeuro dataset")
    dataset = h5["FalconNeuro"]
    if dataset.ndim != 2 or dataset.shape[0] != 4:
        raise ValueError(f"FalconNeuro must have shape (4, N), got {dataset.shape}")
    dimensions = (
        int(_attr(dataset.attrs, "width")),
        int(_attr(dataset.attrs, "height")),
    )
    if min(dimensions) <= 0:
        raise ValueError(f"invalid sensor dimensions {dimensions}")
    return dataset, dimensions


def read_metadata(path: pathlib.Path = H5_PATH) -> dict[str, Any]:
    """Read only the fields needed by the demo."""

    with h5py.File(path, "r") as h5:
        dataset, dimensions = _dataset(h5)
        count = int(dataset.shape[1])
        first = int(dataset[3, 0]) if count else 0
        last = int(dataset[3, -1]) if count else 0
        return {
            "dimensions": dimensions,
            "event_count": count,
            "first_timestamp_us": first,
            "duration_seconds": (last - first) / 1e6,
        }


def validate_events(events: numpy.ndarray, dimensions: tuple[int, int]) -> None:
    if not isinstance(events, numpy.ndarray) or events.dtype.fields is None:
        raise TypeError("events must be a structured numpy array")
    if not {"t", "x", "y"}.issubset(events.dtype.fields):
        raise ValueError("events need t, x, and y fields")
    width, height = dimensions
    if len(events) and (
        numpy.any(events["x"] >= width)
        or numpy.any(events["y"] >= height)
        or numpy.any(events["t"][1:] < events["t"][:-1])
    ):
        raise ValueError("events are out of bounds or not timestamp-sorted")


def load_events(path: pathlib.Path = H5_PATH) -> numpy.ndarray:
    """Load and validate the supplement's `(x,y,polarity,timestamp_us)` rows."""

    with h5py.File(path, "r") as h5:
        dataset, (width, height) = _dataset(h5)
        block = dataset[:]
        if not numpy.issubdtype(block.dtype, numpy.integer):
            raise TypeError("FalconNeuro must contain integers")
        if numpy.any((block[2] != 0) & (block[2] != 1)):
            raise ValueError("invalid polarity")
        events = numpy.zeros(block.shape[1], dtype=DTYPE)
        events["t"] = block[3]
        events["x"] = block[0]
        events["y"] = block[1]
        events["on"] = block[2].astype(bool)
        validate_events(events, (width, height))
        positive = int(_attr(dataset.attrs, "Number of Positive Events", 0))
        negative = int(_attr(dataset.attrs, "Number of Negative Events", 0))
        if positive + negative != len(events):
            raise ValueError("polarity counts do not match the event count")
        if int(numpy.count_nonzero(events["on"])) != positive:
            raise ValueError("decoded polarity counts do not match metadata")
        return events


# The following finite-segment filters preserve the approved baseline's default
# numerical operations. They return masks; True means "remove as noise".
def _neighbor_moments(values: numpy.ndarray):
    total = numpy.zeros_like(values, dtype=numpy.float64)
    total_squared = numpy.zeros_like(values, dtype=numpy.float64)
    count = numpy.zeros(values.shape, dtype=numpy.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = numpy.roll(values, (dy, dx), axis=(0, 1))
            valid = numpy.ones(values.shape, dtype=bool)
            if dy == 1:
                valid[0, :] = False
            elif dy == -1:
                valid[-1, :] = False
            if dx == 1:
                valid[:, 0] = False
            elif dx == -1:
                valid[:, -1] = False
            total += numpy.where(valid, shifted, 0.0)
            total_squared += numpy.where(valid, shifted * shifted, 0.0)
            count += valid
    return total, total_squared, count


def hot_mask(events: numpy.ndarray, dimensions: tuple[int, int]) -> numpy.ndarray:
    width, height = dimensions
    counts = numpy.zeros((height, width), dtype=numpy.float64)
    if len(events):
        numpy.add.at(counts, (events["y"], events["x"]), 1.0)
    total, total_squared, count = _neighbor_moments(counts)
    safe_count = numpy.maximum(count, 1)
    mean = total / safe_count
    variance = numpy.maximum(total_squared / safe_count - mean * mean, 0.0)
    hot = (count > 0) & (counts > mean + 5.5 * numpy.sqrt(variance))
    return hot[events["y"], events["x"]]


def boring_mask(events: numpy.ndarray, dimensions: tuple[int, int]) -> numpy.ndarray:
    width, height = dimensions
    times = events["t"].astype(numpy.float64) * 1e-6
    candidate = numpy.zeros((height, width), dtype=bool)
    if len(events) >= 2:
        pixels = events["y"].astype(numpy.intp) * width + events["x"].astype(numpy.intp)
        order = numpy.argsort(pixels, kind="stable")
        sorted_pixels = pixels[order]
        sorted_times = times[order]
        unique, starts, counts = numpy.unique(
            sorted_pixels, return_index=True, return_counts=True
        )
        for pixel, start, count in zip(unique, starts, counts):
            if (
                count >= 2
                and numpy.std(numpy.diff(sorted_times[start : start + count])) < 1.0
            ):
                candidate.flat[pixel] = True
    neighbors, _, _ = _neighbor_moments(candidate.astype(numpy.float64))
    return (candidate & (neighbors < 3))[events["y"], events["x"]]


def roco_mask(events: numpy.ndarray, dimensions: tuple[int, int]) -> numpy.ndarray:
    width, height = dimensions
    rows = numpy.zeros(width, dtype=numpy.float64)
    columns = numpy.zeros(height, dtype=numpy.float64)
    mask = numpy.zeros(len(events), dtype=bool)
    for index, (x, y) in enumerate(zip(events["x"], events["y"])):
        rows[x] += 1.0
        columns[y] += 1.0
        rows = numpy.maximum(rows - 0.5, 0.0)
        columns = numpy.maximum(columns - 0.5, 0.0)
        mask[index] = rows[x] > 10.0 or columns[y] > 10.0
    return mask


def nnb_mask(
    events: numpy.ndarray, dimensions: tuple[int, int], duration: float
) -> numpy.ndarray:
    width, height = dimensions
    times = events["t"].astype(numpy.float64) * 1e-6
    average_isi = duration / max(len(times), 1)
    threshold = 20_000.0 * average_isi
    last_times = numpy.full((height, width), -numpy.inf, dtype=numpy.float64)
    mask = numpy.zeros(len(events), dtype=bool)
    for index, (x, y, time) in enumerate(zip(events["x"], events["y"], times)):
        x, y = int(x), int(y)
        x0, x1 = max(0, x - 1), min(width, x + 2)
        y0, y1 = max(0, y - 1), min(height, y + 2)
        cutoff = time - threshold
        neighborhood = last_times[y0:y1, x0:x1]
        recent = int(numpy.count_nonzero(neighborhood >= cutoff))
        if last_times[y, x] >= cutoff:
            recent -= 1
        mask[index] = recent < min(3, neighborhood.size - 1)
        last_times[y, x] = time
    return mask


def edf_mask(
    events: numpy.ndarray, dimensions: tuple[int, int], duration: float
) -> numpy.ndarray:
    width, height = dimensions
    times = events["t"].astype(numpy.float64) * 1e-6
    global_density = len(times) / (duration * width * height)
    counts = numpy.zeros((height, width), dtype=numpy.int64)
    recent_indices: collections.deque[int] = collections.deque()
    mask = numpy.zeros(len(events), dtype=bool)
    for index, (x, y, time) in enumerate(zip(events["x"], events["y"], times)):
        x, y = int(x), int(y)
        cutoff = time - 1.0
        while recent_indices and times[recent_indices[0]] < cutoff:
            expired = recent_indices.popleft()
            counts[events["y"][expired], events["x"][expired]] -= 1
        x0, x1 = max(0, x - 5), min(width, x + 6)
        y0, y1 = max(0, y - 5), min(height, y + 6)
        local_count = int(counts[y0:y1, x0:x1].sum())
        area = (x1 - x0) * (y1 - y0)
        mask[index] = local_count / area < 0.75 * global_density
        counts[y, x] += 1
        recent_indices.append(index)
    return mask


def filter_indices(
    events: numpy.ndarray, dimensions: tuple[int, int], duration: float
) -> numpy.ndarray:
    """Return input-aligned indices retained by the five default filters."""

    remaining = numpy.arange(len(events))
    operations = (
        lambda packet: hot_mask(packet, dimensions),
        lambda packet: boring_mask(packet, dimensions),
        lambda packet: roco_mask(packet, dimensions),
        lambda packet: nnb_mask(packet, dimensions, duration),
        lambda packet: edf_mask(packet, dimensions, duration),
    )
    for operation in operations:
        remaining = remaining[~operation(events[remaining])]
    return remaining


def filter_recording(
    events: numpy.ndarray, dimensions: tuple[int, int], segment_seconds: float = 60.0
):
    """Filter segments and return ``(events, original_indices)``.

    The nominal segment duration is also used for the final partial segment's
    NNb/EDF time constants. This matches the approved 83,739-event demo input;
    using the actual final duration instead produces 83,737 events.
    """

    if segment_seconds <= 0:
        raise ValueError("segment_seconds must be positive")
    validate_events(events, dimensions)
    times = events["t"].astype(numpy.float64) / 1e6
    if not len(times):
        return events, numpy.array([], dtype=numpy.int64)
    origin = times[0]
    duration = times[-1] - origin
    retained = []
    for start in numpy.arange(0, duration, segment_seconds):
        end = min(start + segment_seconds, duration + 1e-6)
        mask = (times - origin >= start) & (times - origin < end)
        indices = numpy.flatnonzero(mask)
        retained.append(
            indices[filter_indices(events[mask], dimensions, segment_seconds)]
        )
    indices = (
        numpy.concatenate(retained) if retained else numpy.array([], dtype=numpy.int64)
    )
    return events[indices], indices


def faery_events(
    saved: numpy.ndarray, t0_us: int, start_s: float, end_s: float, faery: Any
):
    start_us = t0_us + round(start_s * 1e6)
    end_us = t0_us + round(end_s * 1e6)
    selected = saved[(saved["t"] >= start_us) & (saved["t"] < end_us)]
    selected = selected[numpy.argsort(selected["t"], kind="stable")]
    events = numpy.zeros(len(selected), dtype=faery.EVENTS_DTYPE)
    events["t"] = selected["t"].astype(numpy.uint64) - numpy.uint64(t0_us)
    events["x"] = selected["x"]
    events["y"] = selected["y"]
    events["on"] = selected["on"]
    return events


def faery_module():
    """Import Faery lazily so model and filter use do not require it."""

    try:
        import faery
    except ImportError as error:
        raise RuntimeError("Faery is not on PYTHONPATH; see README.md") from error
    return faery


def segment_frames(
    segment: int,
    device: torch.device,
    fps: float = 5.0,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
):
    """Yield filtered event frames as regularized Torch tensors."""

    faery = faery_module()
    metadata = read_metadata()
    saved = numpy.load(FILTERED_PATH)
    start = segment * 60.0 if start_s is None else float(start_s)
    requested_end = start + 60.0 if end_s is None else float(end_s)
    end = min(requested_end, float(metadata["duration_seconds"]))
    if fps <= 0 or end <= start:
        raise ValueError("invalid frame rate or interval")
    events = faery_events(
        saved, int(metadata["first_timestamp_us"]), start, end, faery
    )
    width, height = metadata["dimensions"]
    frame_count = math.ceil((end - start) * fps)
    regular = (
        faery.events_stream_from_array(events, dimensions=(width, height))
        .regularize(frequency_hz=fps, start=start * faery.s)
        .packet_slice(0, frame_count)
    )
    yield from regular.to_torch_frames(dtype="f32", device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=FILTERED_PATH)
    args = parser.parse_args()
    events = load_events()
    filtered, indices = filter_recording(events, read_metadata()["dimensions"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    numpy.save(args.output, filtered)
    numpy.save(
        args.output.with_name(args.output.stem + "_original_indices.npy"), indices
    )
    print(f"wrote {args.output}: retained {len(filtered)}/{len(events)} events")


if __name__ == "__main__":
    main()
