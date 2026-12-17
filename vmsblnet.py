"""VM-SBLNet inference on co-registered complex SAR images."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def phase_slope(operator, grid):
    """Estimate d(arg A)/dh in radians per metre along the last axis."""
    delta = (operator[..., 1:] * operator[..., :-1].conj()).angle() / grid.diff()
    inner = (delta[..., 1:] + delta[..., :-1]) * 0.5
    return torch.cat((delta[..., :1], inner, delta[..., -1:]), dim=-1)


def neighborhood(slc, operator, scale):
    """Two pairs of leave-one-out moments, in the checkpoint's channel order."""
    norm = slc.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    normalized = slc / norm
    power = (normalized @ operator.conj()).abs().square() / slc.size(-1)
    channels = torch.cat((power, norm / scale), dim=-1).permute(2, 0, 1)
    moments = []
    for size in (3, 7):
        mean = F.avg_pool2d(channels, size, 1, size // 2, count_include_pad=False)
        count = F.avg_pool2d(torch.ones_like(channels[:1]), size, 1, size // 2) * size**2
        others = (mean * count - channels) / (count - 1).clamp_min(1)
        intensity = others[-1:].clamp_min(0).log1p()
        moments.extend((others[:-1], intensity.expand_as(others[:-1])))
    return torch.stack(moments, dim=-1).permute(1, 2, 0, 3)


def features(echo, operator, ground, span, scale, context):
    """Build ten central features and four neighborhood features per anchor."""
    n = echo.size(1)
    norm = echo.norm(dim=1, keepdim=True).clamp_min(1e-9)
    u = echo / norm
    dictionary = operator / math.sqrt(n)
    rms = echo.abs().square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    z = torch.einsum("bnh,bn->bh", operator.conj(), echo / rms) / n
    mag = z.abs()
    peak = mag.argmax(1)
    atom = operator.gather(2, peak[:, None, None].expand(-1, n, 1))
    psf = (operator.conj() * atom).mean(1).abs()
    index = torch.linspace(0, 1, z.size(1), device=echo.device)
    center = torch.stack((
        z.real, z.imag, mag, psf, index.expand_as(mag),
        (norm / scale).log1p().expand_as(mag),
        (ground[:, None] / 1000).expand_as(mag),
        torch.full_like(mag, n / 40), torch.full_like(mag, span / 20),
        mag.amax(1, keepdim=True).expand_as(mag),
    ), dim=-1)
    return u, dictionary, torch.cat((center, context), dim=-1).transpose(1, 2).contiguous()


def evidence_gradients(u, dictionary, slope, offset, log_power):
    """One complex covariance solve supplies both real gradients."""
    d = dictionary * torch.exp(1j * slope * offset[:, None, :])
    power = log_power.exp()
    covariance = (d * power[:, None, :]) @ d.mH
    covariance = covariance + 0.01 * torch.eye(d.size(1), device=d.device, dtype=d.dtype)
    solution = torch.linalg.solve(covariance, torch.cat((u.unsqueeze(-1), d), dim=2))
    w, basis = solution[:, :, :1], solution[:, :, 1:]
    residual = basis - w * (d.conj() * w).sum(1).conj()[:, None, :]
    gs = power * (d.conj() * residual).sum(1).real
    gx = 2 * power * ((1j * slope * d).conj() * residual).sum(1).real
    return gs, gx


class VMSBLNet(nn.Module):
    """Three shared variable-metric steps. Returns support logits and offsets in metres."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(14, 48, 5, padding=2), nn.SiLU(),
            nn.Conv1d(48, 48, 7, padding=3), nn.SiLU(),
            nn.Conv1d(48, 32, 5, padding=2), nn.SiLU(),
        )
        self.init = nn.Conv1d(32, 1, 1)
        self.metric = nn.Sequential(
            nn.Conv1d(36, 32, 3, padding=1), nn.SiLU(), nn.Conv1d(32, 2, 1),
        )

    @torch.inference_mode()
    def forward(self, u, dictionary, slope, inputs):
        encoded = self.enc(inputs)
        s = self.init(encoded)[:, 0].clamp(-10, 6) - 5
        x = torch.zeros_like(s)
        for _ in range(3):
            gs, gx = evidence_gradients(u, dictionary, slope, x, s)
            state = torch.stack((s, x, gs, gx), dim=1)
            ms, mx = self.metric(torch.cat((encoded, state), dim=1)).sigmoid().unbind(1)
            s = (s - 2 * ms * gs.clamp(-2, 2)).clamp(-16, 2)
            x = (x - 8 * mx * gx).clamp(-1, 1)
        return s + 5, x


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model = VMSBLNet()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, slc, operator, grid, ground, span, scale, slope=None,
            tile_rows=16, batch_size=2048, top_k=1):
    """Yield range slices, logits, anchor indices and refined coordinates on CPU."""
    device = next(model.parameters()).device
    rows, cols, passes = slc.shape
    grid = torch.as_tensor(grid, dtype=torch.float32, device=device)
    ground = torch.as_tensor(ground, dtype=torch.float32, device=device)
    operator = torch.as_tensor(operator, dtype=torch.complex64, device=device)
    if slope is None:
        slope = phase_slope(operator, grid)
    else:
        slope = torch.as_tensor(slope, dtype=torch.float32, device=device)
    operator = operator.expand(rows, passes, len(grid))
    slope = slope.expand(rows, passes, len(grid))

    for first in range(0, rows, tile_rows):
        last = min(first + tile_rows, rows)
        # The largest neighborhood is 7 x 7. Keep its halo across tile boundaries.
        lo, hi = max(first - 3, 0), min(last + 3, rows)
        tile = torch.as_tensor(slc[lo:hi], device=device, dtype=torch.complex64)
        context = neighborhood(tile, operator[lo:hi], scale)
        center = slice(first - lo, last - lo)
        context = context[center].reshape(-1, len(grid), 4)
        echoes = tile[center].reshape(-1, passes)
        outputs = []
        for start in range(0, len(echoes), batch_size):
            stop = min(len(echoes), start + batch_size)
            r = first + torch.arange(start, stop, device=device) // cols
            u, d, f = features(echoes[start:stop], operator[r], ground[r], span,
                               scale, context[start:stop])
            logits, offsets = model(u, d, slope[r], f)
            if top_k == len(grid):
                indices = torch.arange(len(grid), device=device).expand_as(logits)
            else:
                logits, indices = logits.topk(top_k, dim=1)
                offsets = offsets.gather(1, indices)
            outputs.append((logits, indices, grid[indices] + offsets))
        values = tuple(torch.cat(chunk).reshape(last - first, cols, top_k).cpu().numpy()
                       for chunk in zip(*outputs))
        yield slice(first, last), values
