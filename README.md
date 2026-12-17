# VM-SBLNet

**Variable-metric sparse Bayesian unfolding for elevation super-resolution and continuous localization in TomoSAR**

VM-SBLNet estimates the elevation of scatterers from co-registered complex SAR images. It refines the position and scattering power of each candidate together. A shared variable metric adjusts the updates using the multi-baseline observations and the responses of neighboring pixels.

![VM-SBLNet architecture from multi-pass SLC observations to continuous elevation estimates. The insets show the Bayesian evidence gradients and the learned metric.](assets/vm-sblnet.png)

*Figure 4. Each unfolding step uses the same complex covariance solve for the power and elevation gradients. The network uses 30,883 parameters across three steps.*

This release contains **inference code only**. A compatible checkpoint must be supplied locally. Weights, datasets and training code are not included.

## Installation

Use Python 3.9 or later. For GPU inference, install a CUDA-compatible PyTorch build.

```bash
git clone https://github.com/SihaoDong/VM-SBLNet.git
cd VM-SBLNet
python -m pip install -r requirements.txt
python infer.py --help
```

## Reconstruct a scene

Use a NumPy archive with co-registered observations, baselines and a steering matrix. The checkpoint may be a PyTorch state dictionary or a dictionary with a `model` key.

```bash
python infer.py --input scene.npz --weights /path/to/checkpoint.pt \
  --output results/scene.npz --device auto
```

Each output pixel contains the strongest candidate by default. Use `--top-k 100` to retain the full set of refined elevations and support logits for multi-scatterer analysis. Intermediate values of `--top-k` return the highest scoring candidates. Two adjacent candidates can correspond to the same scatterer.

### Input arrays

Here `R`, `C` and `N` denote range cells, azimuth cells and passes. Keep the same pass order in all arrays.

| Key | Shape | Description |
| --- | --- | --- |
| SLC_stack | R × C × N | Complex samples after registration and phase calibration |
| baselines_m | N | Signed baseline positions in metres |
| A | N × 100 or R × N × 100 | Shared or range-dependent forward operator with unit-modulus entries |
| height_grid_m | 100 | Increasing anchor positions in metres. Defaults to 0, 2, …, 198 |
| ground_range_m | R | Reference ground ranges in metres. Defaults to zero for acquisitions without this feature |
| azimuth_m | C | Azimuth coordinates in metres for 3D output |
| phase_slope_rad_m | N or R × N | Optional signed phase derivatives for a linear-phase model. With A, derivatives can also be given per anchor, matching A |
| amplitude_scale | scalar | Optional scene-wide 98th percentile of the per-pixel observation norms. Supply this when processing a crop of a larger scene |

With A, the default phase slopes come from the phase increments between consecutive columns. For linear phase, you can omit A and supply signed slopes instead. The program then builds the operator as exp(i · slope · height). For a tomographic coordinate oblique to the vertical, the output uses the same coordinate as the input grid.

### Spherical-wave geometry

If you have platform geometry instead of A, provide both coordinate axes and a JSON file with the following fields. Replace the example values with your acquisition parameters.

```json
{
  "carrier_frequency_hz": 9600000000.0,
  "incident_angle_deg": 37.0,
  "squint_angle_deg": 0.0,
  "center_slant_range_m": 2456.442,
  "view_mode": 1
}
```

```bash
python infer.py --input scene.npz --geometry geometry.json \
  --weights /path/to/checkpoint.pt --output results/cloud.npz
```

The reference position is defined in the ground-range and height plane. The view sign is +1 or −1. With an explicit A, that operator takes precedence and the JSON geometry supplies the coordinate conversion. Use this conversion only when the grid represents vertical height in the same reference geometry.

## Outputs

The output NPZ stores `height_m`, `support_logits` and `anchor_index` with shape R × C × K, along with `height_grid_m` and `valid_mask`. The index refers to the initial anchor. The refined elevation includes a continuous correction of up to one metre. With K = 100 the last axis follows grid order. For K < 100 it follows descending logit order. All-zero pixels receive an invalid mask, NaN elevations and index −1.

With `--geometry`, the archive also includes `xyz_m` in local cross-track, azimuth and vertical coordinates. To extract the primary candidates from the default output, use

```python
import numpy as np

with np.load("results/cloud.npz") as result:
    points = result["xyz_m"][..., 0, :][result["valid_mask"]]
    logits = result["support_logits"][..., 0][result["valid_mask"]]
```

The output contains candidate points before any site-specific filtering, georeferencing or voxel sampling. Reduce `--batch-size` or `--tile-rows` to lower memory use. Tiles include a three-row halo so the 3 × 3 and 7 × 7 neighborhoods extend across tile boundaries.
