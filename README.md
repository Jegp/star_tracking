# Spatio-temporal receptive fields for star tracking

This demonstration shows how **temporal receptive fields, oriented spatial
filters, and persistent track fitting** can turn an event-camera recording into
moving trail candidates and a shared motion estimate.

```text
Filtered events
  → Norse temporal receptive fields (0.5, 1, 2, 4, 8 s)
  → 12 oriented spatial filters (0°…165°)
  → strongest orientation at each pixel
  → local-maximum trail proposals
  → persistent linear-track fitting
  → robust dominant-flow estimate
```

Temporal filtering integrates each pixel's history at several time scales.
Spatial filtering responds to elongated trails without requiring their direction
to be known in advance. Tracking then favors candidates that persist and move
consistently instead of isolated single-frame peaks.

## Inspect the result

- [`star_tracking_10x.mp4`](star_tracking_10x.mp4) — 976×686, 50 fps, 298
  frames, 5.96 seconds; 10× forward playback followed by reverse playback.
- [`star_tracking_10x_poster.png`](star_tracking_10x_poster.png) — a full-size
  frame from the video.
- [`contact_sheet.png`](contact_sheet.png) — nine frames across forward and
  reverse playback.
- [`verification.txt`](verification.txt) — numerical diagnostics for the
  120–150 second interval.

The video has seven panels:

- **Upper left:** the raw, unfiltered recording.
- **Upper right:** persistent trail proposals, recent paths, velocity arrows,
  and the robust shared-flow estimate.
- **Bottom row:** the five polarity-averaged temporal receptive-field outputs,
  labeled by time constant. They use grayscale, a shared fixed display scale of
  `0.0358327813447`, and gamma `1/3` so faint long-scale responses remain
  visible. This normalization affects only the display.

Cyan tracks are consistent with the estimated shared flow. Magenta marks
residual-motion candidates whose object class is **unconfirmed**; they are not
confirmed satellites. Gray markers appear while the flow estimate is warming
up. Faery's `rewind` option plays the frames forward and then backward without
duplicating endpoint frames.

## Verified diagnostics

For the 120–150 second interval:

| Diagnostic | Angle-specific readout | Orientation-bank readout |
|---|---:|---:|
| Proposals | 625 | 1,941 |
| Valid candidate-frame track links | 455 | 1,145 |
| Active persistent tracks at the final readout | 3 | 10 |

The orientation-bank readout ends with dominant flow
`(-0.0134, 1.1938)` px/s. It matches 61.60% of the angle-specific coordinates
within 1 px, and 80.16% of its proposals lie outside that coordinate set. These
are **coverage and persistence diagnostics, not accuracy metrics**. The proposal
threshold is deliberately permissive (`0.35`); tracking rejects or leaves many
noisy proposals unvalidated.

## Files

```text
~/stars/
├── model.py       # independent PyTorch/Norse model and temporal filters
├── event_io.py    # HDF5/NumPy input, noise filters, and frame regularization
├── tracking.py    # persistent tracks, dominant flow, and residual motion
├── evaluate.py    # inference and diagnostic comparisons; imports model.py
├── visualize.py   # seven-panel Faery renderer
├── demo.py        # command-line entry point
├── run.sh         # one-command runner for the supplied environment
├── requirements.txt  # pinned upstream Faery/Norse branches and Python dependencies
├── test_stars.py  # focused regression and rendering tests
├── data/          # required recording and filtered-event fixtures
└── faery/         # Faery dependency checkout
```

`model.py` has no project I/O, Faery, NumPy, h5py, or PIL imports. The optional
`adjacent_bandpass` and `soft_polarity_gate` functions retain temporal-bandpass
and noise-gating ideas for extensions; neither is used by the default readout.
Norse is a separate checkout at `~/norse`.

## Dataset

The recording is **Dataset 1: Ram Stars Set** from Wilcox et al., “Event-Based
Vision Sensor Lifetime Degradation in Low Earth Orbit,” *Sensors* 2025, 25,
6599. The [paper](https://doi.org/10.3390/s25216599) is open access under
CC BY 4.0. Download its
[supplementary material](https://www.mdpi.com/article/10.3390/s25216599/s1)
and extract Dataset 1. Project background is also available at
<https://www.undr.space/>.

No download is needed to rerun this repository: the extracted recording is
included at `data/falcon-neuro/extracted/Ram Stars.h5`. To use a fresh download,
place its HDF5 file at that path or change `H5_PATH` in `event_io.py`. The loader
expects a `FalconNeuro` dataset with shape `(4, N)` containing
`(x, y, polarity, timestamp_us)` rows, plus `width`, `height`, and polarity-count
attributes. It reads this HDF5 representation, not the original `.out` binary.

The included recording is from the Falcon Neuro **RAM camera**, with 240×180
pixels, 452,906 events, and a duration of approximately 180 seconds. Its original
binary filename was `20240709_15_Ukraine_2024-07-09_20~07~07.out`, corresponding
to 2024-07-09 20:07:07 UTC. The filtered fixtures in `data/falcon-neuro/analysis/`
retain 83,739 events and can be regenerated with `./run.sh --filter`.

## Quick start

The required upstream branches are **Faery `skills`** and **Norse `rf`**;
`requirements.txt` installs both directly from their upstream repositories.

Install Python 3.10+, Git, a Rust toolchain, `nasm`, and Clang development
headers (needed to build Faery). For GPU execution, first install the appropriate
CUDA-enabled PyTorch wheel from
<https://pytorch.org/get-started/locally/>. Then clone and set up an environment:

```sh
git clone https://github.com/jegp/star_tracking && cd star_tracking
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the demonstration and tests:

```sh
# Render the default 120–150 s video and write verification.txt
./run.sh --verify

# Run diagnostics without rendering
./run.sh --no-video --verify

# Run the tests
./run.sh --test

# Regenerate the filtered NumPy input and its original-index fixture
./run.sh --filter
```

`run.sh` prefers the `.venv/bin/python` beside the script, then falls back to
`python3` on `PATH`. It needs no checkout-specific Norse or Faery paths. Override
the interpreter with `PYTHON=/path/to/python ./run.sh ...`. CPU execution is
supported with `./run.sh --device cpu ...`.

Use `--start-s`, `--end-s`, `--output`, `--speed`, and `--device` to override the
defaults. The model uses 100 Hz temporal updates (`dt=0.01`) and 5 Hz readout
(stride 20). Spatial kernels are zero-sum, with along/across scales `4/0.5` px,
radius `6` px, surface scale `0.003`, and non-maximum-suppression distance `10`
px.

## Reuse the model

```python
import torch
from model import DirectionAgnosticTrailModel

angles = tuple(float(value) for value in range(0, 180, 15))
model = DirectionAgnosticTrailModel(
    torch.Size([2, 180, 240]),
    dt=0.01,
    temporal_scales=(0.5, 1.0, 2.0, 4.0, 8.0),
    angle_groups=tuple(angles for _ in range(5)),
    surface_scale=0.003,
    spatial_across=0.5,
    min_distance=10,
    max_detections=16,
).to("cuda")

state = None
for index, frame in enumerate(frames):  # 100 Hz `(2, height, width)` frames
    temporal, state = model.temporal_step(frame, state)
    if (index + 1) % 20 == 0:  # 5 Hz readout
        rows, selected_orientations = model.proposal_readout(
            temporal, threshold=0.35
        )
```

Each row is `(x, y, score)`. Temporal state and readout are decoupled so another
pipeline can choose its own readout rate.

## Scope and extensions

- There are no ground-truth labels or calibrated camera astrometry, so this is a
  qualitative motion demonstration, not a star-identity or detection-accuracy
  evaluation.
- High-recall proposals include noise, and some trails are missed. Persistence
  improves the yield but does not prove object identity.
- Dominant flow is estimated from the same candidate tracks; it is not an
  independent measurement of true star-field motion.
- Residual candidates can be edge artifacts or track-switching errors.
- Useful next steps are constant-velocity/Kalman or multi-hypothesis tracking,
  labeled tuning if suitable data becomes available, and multi-frame evidence
  before making any satellite claim.
- Star identity requires a separate astrometry work package: camera calibration,
  timing, attitude, and catalog propagation (Gaia/Hipparcos).

## References

### Falcon Neuro

1. McHarg, M. G., Jones, I. R., Wilcox, Z., Balthazor, R. L., Marcireau, A., &
   Cohen, G. (2024). “Falcon Neuro space-based observations of lightning using
   event-based sensors.” *Frontiers in Remote Sensing*, 5, 1436898.
   <https://doi.org/10.3389/frsen.2024.1436898>
2. Wilcox, Z., Graca, R., McReynolds, B., Williams, J., Afshar, S., Marcireau,
   A., McHarg, M. G., & Cohen, G. (2025). “Event-Based Vision Sensor Lifetime
   Degradation in Low Earth Orbit.” *Sensors*, 25, 6599.
   <https://doi.org/10.3390/s25216599>. The supplementary material includes the
   **Ram Stars Set** used in this demonstration.

### Method

3. Pedersen, J. E., Conradt, J., & Lindeberg, T. (2025). “Covariant
   spatio-temporal receptive fields for spiking neural networks.” *Nature
   Communications*. <https://doi.org/10.1038/s41467-025-63493-0>
   ([arXiv:2405.00318](https://arxiv.org/abs/2405.00318)). This paper provides
   the theoretical background for the spatio-temporal receptive-field approach.
4. Pedersen, J. E., Lindeberg, T., & Gerstoft, P. (2026). “Encoding and Decoding
   Temporal Signals with Spiking Bandpass Wavelets.” *arXiv*:2605.09770.
   <https://doi.org/10.48550/arXiv.2605.09770>. This paper provides background
   for the temporal multi-scale and bandpass filtering extensions.
