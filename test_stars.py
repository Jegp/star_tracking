import math

import h5py
import numpy
import pytest
import torch
from PIL import Image

import evaluate
import event_io
import model
import tracking
import visualize


def test_hdf5_loader_reads_metadata_and_events(tmp_path):
    path = tmp_path / "events.h5"
    rows = numpy.array(
        [[2, 1, 2], [3, 4, 3], [1, 0, 1], [100, 200, 300]], dtype=numpy.uint64
    )
    with h5py.File(path, "w") as h5:
        dataset = h5.create_dataset("FalconNeuro", data=rows)
        dataset.attrs["width"] = 5
        dataset.attrs["height"] = 6
        dataset.attrs["Number of Positive Events"] = 2
        dataset.attrs["Number of Negative Events"] = 1

    metadata = event_io.read_metadata(path)
    events = event_io.load_events(path)

    assert metadata["dimensions"] == (5, 6)
    assert metadata["event_count"] == 3
    assert metadata["duration_seconds"] == 0.0002
    assert events["t"].tolist() == [100, 200, 300]
    assert events["x"].tolist() == [2, 1, 2]
    assert events["y"].tolist() == [3, 4, 3]
    assert events["on"].tolist() == [True, False, True]


def test_filter_reproduces_saved_events_and_indices():
    raw = event_io.load_events()
    filtered, indices = event_io.filter_recording(
        raw, event_io.read_metadata()["dimensions"]
    )
    expected = numpy.load(event_io.FILTERED_PATH)
    expected_indices = numpy.load(
        event_io.FILTERED_PATH.with_name("ram_stars_filtered_original_indices.npy")
    )
    assert len(filtered) == 83_739
    assert numpy.array_equal(indices, expected_indices)
    for field in ("t", "x", "y", "on"):
        assert numpy.array_equal(filtered[field], expected[field])


def test_orientation_bank_configuration():
    metadata, config = evaluate.model_configuration()
    assert metadata["dimensions"] == (240, 180)
    assert config["temporal_scales"] == (0.5, 1.0, 2.0, 4.0, 8.0)
    assert len(config["angle_groups"]) == 5
    assert all(len(group) == 12 for group in config["angle_groups"])
    assert config["angle_groups"][0][0] == 0.0
    assert config["angle_groups"][0][-1] == 165.0
    assert config["spatial_across"] == 0.5
    assert config["surface_scale"] == 0.003
    assert config["proposal_threshold"] == 0.35


def test_local_proposals_are_direction_agnostic():
    score = torch.zeros(32, 32)
    score[20, 4:28] = 0.8
    score[4:28, 16] = 0.9
    rows = model.local_proposals(score, 0.55, min_distance=5)
    assert any(
        abs(float(row[0]) - 16) < 1 and abs(float(row[1]) - 20) > 2 for row in rows
    )
    assert any(
        abs(float(row[1]) - 20) < 1 and abs(float(row[0]) - 16) > 2 for row in rows
    )


def test_retained_bandpass_and_soft_gate():
    temporal = torch.tensor([1.0, 0.5, 0.25]).reshape(3, 1, 1)
    torch.testing.assert_close(
        model.adjacent_bandpass(temporal), torch.tensor([0.5, 0.25]).reshape(2, 1, 1)
    )
    values = torch.tensor([[[[1.0]], [[0.1]]], [[[0.1]], [[1.0]]]])
    torch.testing.assert_close(
        model.soft_polarity_gate(values, 0), values.mean(dim=1)
    )
    gated = model.soft_polarity_gate(values, 1)
    assert float(gated.abs().sum()) < float(values.mean(dim=1).abs().sum())


def test_zero_sum_kernels_and_oriented_ridge_readout():
    kernels = model.oriented_kernels((0, 90))
    torch.testing.assert_close(
        kernels.sum(dim=(2, 3)), torch.zeros(2, 1), atol=1e-6, rtol=0
    )
    score = torch.full((32, 32), 1e-6)
    score[8:24, 16] = 0.9
    score[16, 16] = 0.95
    angles = torch.full_like(score, math.pi / 2)
    rows = model.centroid_rows(score, angles, min_distance=5)
    assert any(torch.allclose(row[:2], torch.tensor([16.0, 16.0])) for row in rows)


def elliptical_frame():
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    return torch.exp(-((xx - 16) ** 2 / 2 + (yy - 16) ** 2 / 32))[None]


def small_model(device="cpu"):
    return model.TrailMatcher(
        torch.Size([1, 32, 32]),
        dt=0.01,
        temporal_scales=(0.07, 0.2),
        angle_groups=((0,), (90,)),
        surface_scale=None,
        min_distance=5,
    ).to(device)


def test_orientation_selection_and_decoupled_readout():
    matcher = small_model()
    frame = elliptical_frame()
    with torch.inference_mode():
        state = None
        for _ in range(50):
            temporal, state = matcher.temporal_step(frame, state)
        surface, score, centroids, selected = matcher.readout(temporal)
        expected, expected_state = matcher(frame)
        temporal, state = matcher.temporal_step(frame)
        actual = matcher.readout(temporal)

    assert surface.shape == score.shape == (32, 32)
    assert any(
        torch.allclose(row[:2], torch.tensor([16.0, 16.0]), atol=0.25)
        for row in centroids
    )
    assert float(matcher.channel_angles[selected[16, 16]]) == pytest.approx(math.pi / 2)
    for expected_value, actual_value in zip(expected, actual):
        torch.testing.assert_close(expected_value, actual_value)
    torch.testing.assert_close(expected_state.v, state.v)


def test_track_flow_separates_independent_motion():
    dt = 0.2
    star_velocity = numpy.array([0.2, 1.0])
    satellite_velocity = numpy.array([4.0, -1.0])
    starts = numpy.array([[10.0, 10.0], [50.0, 20.0], [80.0, 40.0], [20.0, 60.0]])
    velocities = numpy.stack(
        (star_velocity, star_velocity, star_velocity, satellite_velocity)
    )
    tracker = tracking.FlowTracker(dt=dt)
    first = tracker.update(starts)
    assert not first["valid"].any()
    assert not first["residual_valid"].any()
    for frame in range(1, 20):
        result = tracker.update(starts + frame * dt * velocities)

    numpy.testing.assert_allclose(result["center"], star_velocity, atol=1e-8)
    numpy.testing.assert_allclose(result["flow"][3], satellite_velocity, atol=1e-8)
    assert numpy.all(numpy.linalg.norm(result["residual"][:3], axis=1) < 1e-8)
    assert numpy.linalg.norm(result["residual"][3]) > 4
    assert result["residual_valid"].all()
    assert tracking.persistent_track_count(tracker) == 4


def test_coordinate_matching():
    a = numpy.array([[0.0, 0.0], [10.0, 10.0]])
    b = numpy.array([[0.5, 0.0], [20.0, 20.0]])
    assert evaluate.matched_count(a, b) == 1
    assert evaluate.matched_count(a, a) == 2
    assert evaluate.matched_count(numpy.empty((0, 2)), a) == 0


def test_inference_decouples_rates_and_captures_temporal_fields(monkeypatch):
    def frames(_segment, _device, **_kwargs):
        for _ in range(120):
            yield torch.ones(1, 8, 8)

    monkeypatch.setattr(event_io, "segment_frames", frames)
    results, _ = evaluate.run_inference(
        0,
        1,
        torch.Size([1, 8, 8]),
        {
            "temporal_scales": (0.1,),
            "angle_groups": ((0,),),
            "surface_scale": None,
        },
        torch.device("cpu"),
        rate=100,
        include_temporal=True,
    )
    assert len(results) == 5
    for result in results:
        assert result["proposals"].shape[1] == 3
        assert result["temporal"].shape == (1, 8, 8)
        assert float(result["temporal"].max()) > 0
        assert result["flow"]["points"].shape[1] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_model_cuda_matches_cpu():
    cpu = small_model()
    gpu = small_model("cuda")
    frame = elliptical_frame()
    with torch.inference_mode():
        expected, _ = cpu(frame)
        actual, _ = gpu(frame.cuda())
    torch.testing.assert_close(expected[0], actual[0].cpu(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(expected[2], actual[2].cpu(), atol=1e-4, rtol=1e-4)
    assert torch.equal(expected[3], actual[3].cpu())


def test_short_faery_video_smoke(tmp_path):
    metadata, config = evaluate.model_configuration()
    width, height = metadata["dimensions"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results, _ = evaluate.run_inference(
        130,
        131,
        torch.Size([2, height, width]),
        config,
        device,
        include_temporal=True,
    )
    assert len(results) == math.ceil(1 * evaluate.READOUT_FPS)
    assert sum(len(result["proposals"]) for result in results) > 0
    output = tmp_path / "smoke.mp4"
    assert visualize.render_video(results, output, 130, 131, speed=10) == output
    assert output.stat().st_size > 0
    with Image.open(tmp_path / "smoke_poster.png") as poster:
        assert poster.size == (976, 686)
