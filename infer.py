"""Run VM-SBLNet on a registered complex SAR stack."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vmsblnet import load_model, predict


def axis(value, name, length):
    a = np.asarray(value)
    if np.iscomplexobj(a) or a.size != length or not np.isfinite(a).all():
        raise ValueError(f"{name} needs {length} finite real values")
    return a.reshape(-1).astype(np.float64)


def reference_position(meta):
    incidence, squint = np.deg2rad([meta["incident_angle_deg"], meta["squint_angle_deg"]])
    view = float(meta["view_mode"])
    distance = float(meta["center_slant_range_m"]) * np.cos(squint)
    if view not in (-1, 1) or not np.isfinite([incidence, distance]).all() or distance <= 0:
        raise ValueError("invalid reference geometry")
    return distance * np.sin(incidence) * view, distance * np.cos(incidence)


def cross_track(ground, height, meta):
    rx, rh = reference_position(meta)
    delta = ground - rx
    square = delta**2 + rh**2 - (rh - height)**2
    if np.any(square < 0):
        raise ValueError("the elevation grid extends outside the slant-range sphere")
    return rx + np.sign(delta) * np.sqrt(square)


def spherical_operator(ground, baselines, grid, meta):
    frequency = float(meta["carrier_frequency_hz"])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("carrier_frequency_hz must be positive")
    angle = np.deg2rad(meta["incident_angle_deg"])
    rx0, rh0 = reference_position(meta)
    rx = rx0 + baselines * np.cos(angle)
    rh = rh0 - float(meta["view_mode"]) * baselines * np.sin(angle)
    target = cross_track(ground[:, None], grid[None, :], meta)
    r0 = np.hypot(ground[:, None] - rx, rh)
    r1 = np.hypot(target[:, None, :] - rx[:, None], rh[:, None] - grid)
    return np.exp(-4j * np.pi * frequency / 299792458.0 * (r1 - r0[..., None]))


def reconstruct(model, data, meta=None, *, top_k=1, tile_rows=16, batch_size=2048):
    slc = np.asarray(data["SLC_stack"])
    if slc.ndim != 3 or not np.iscomplexobj(slc) or not np.isfinite(slc).all():
        raise ValueError("SLC_stack must be a finite complex array [range, azimuth, passes]")
    rows, cols, n = slc.shape
    if rows < 1 or cols < 1 or n < 2 or min(tile_rows, batch_size) < 1 or not 1 <= top_k <= 100:
        raise ValueError("check image dimensions, pass count, tile size, batch size and top_k")
    slc = slc.astype(np.complex64, copy=False)
    b = axis(data["baselines_m"], "baselines_m", n)
    grid = axis(data.get("height_grid_m", np.arange(100) * 2), "height_grid_m", 100)
    if np.any(np.diff(grid) <= 0):
        raise ValueError("height_grid_m must be strictly increasing")
    if meta is not None and ("ground_range_m" not in data or "azimuth_m" not in data):
        raise ValueError("--geometry requires ground_range_m and azimuth_m")
    g = axis(data.get("ground_range_m", np.zeros(rows)), "ground_range_m", rows)
    slope = data.get("phase_slope_rad_m")
    if slope is not None:
        slope = np.asarray(slope)
        if (np.iscomplexobj(slope) or not np.isfinite(slope).all()
                or slope.shape not in ((n,), (rows, n), (n, 100), (rows, n, 100))):
            raise ValueError("invalid phase_slope_rad_m shape or values")
        if slope.shape in ((n,), (rows, n)):
            slope = slope[..., None]
    op = data.get("A")
    if op is None:
        if meta is not None:
            op = spherical_operator(g, b, grid, meta)
        elif slope is not None and slope.shape[-1] == 1:
            op = np.exp(1j * slope * grid)
        else:
            raise ValueError("provide A, --geometry, or a constant phase slope per pass")
    if (op.shape not in ((n, 100), (rows, n, 100)) or not np.iscomplexobj(op)
            or not np.allclose(np.abs(op), 1, atol=1e-4)):
        raise ValueError("A must have unit-modulus complex entries and shape [N,100] or [R,N,100]")

    norms = np.linalg.norm(slc, axis=2)
    valid = norms > 0
    if "amplitude_scale" in data:
        scale = float(axis(data["amplitude_scale"], "amplitude_scale", 1)[0])
    else:
        scale = float(np.quantile(norms, 0.98))
    if not valid.any() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("need nonzero observations and a positive amplitude_scale")
    size = (rows, cols, top_k)
    logits = np.empty(size, dtype=np.float32)
    heights = np.empty(size, dtype=np.float32)
    indices = np.empty(size, dtype=np.int16)
    for section, (score, index, height) in predict(
        model, slc, op, grid, g, float(np.ptp(b)), scale, slope,
        tile_rows=tile_rows, batch_size=batch_size, top_k=top_k,
    ):
        logits[section], indices[section], heights[section] = score, index, height
    if not np.isfinite(logits).all() or not np.isfinite(heights).all():
        raise ValueError("non-finite predictions, check the input scale and checkpoint")
    logits[~valid], heights[~valid], indices[~valid] = -np.inf, np.nan, -1
    out = dict(support_logits=logits, height_m=heights, anchor_index=indices,
               height_grid_m=grid, valid_mask=valid)
    if meta is not None:
        az = axis(data["azimuth_m"], "azimuth_m", cols)
        x = cross_track(g[:, None, None], heights, meta)
        xyz = np.stack((x, np.broadcast_to(az[None, :, None], size), heights), axis=-1)
        xyz[~valid] = np.nan
        out["xyz_m"] = xyz
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="registered scene .npz")
    parser.add_argument("--weights", type=Path, required=True, help="local VM-SBLNet state dictionary")
    parser.add_argument("--output", type=Path, required=True, help="output .npz")
    parser.add_argument("--geometry", type=Path, help="spherical reference geometry JSON")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--top-k", type=int, default=1, help="candidates per pixel, 100 returns all in grid order")
    parser.add_argument("--tile-rows", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.resolve() in {
        path.resolve() for path in (args.input, args.weights, args.geometry) if path
    }:
        parser.error("output must be a separate .npz file")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    try:
        model = load_model(args.weights, device)
        meta = json.loads(args.geometry.read_text(encoding="utf-8")) if args.geometry else None
        with np.load(args.input, allow_pickle=False) as data:
            result = reconstruct(model, data, meta, top_k=args.top_k,
                                 tile_rows=args.tile_rows, batch_size=args.batch_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **result)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"{result['valid_mask'].sum():,} valid pixels on {device} → {args.output}")


if __name__ == "__main__":
    main()
