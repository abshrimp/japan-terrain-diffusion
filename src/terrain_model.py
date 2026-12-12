"""EDM base and conditional Haar detail models. Inputs in metres, NCHW."""

import torch
import torch.nn.functional as F

from edm import EDM
from networks import UNet


def split(z):
    a, b, c, d = F.pixel_unshuffle(z, 2).chunk(4, 1)
    return (a + b + c + d) / 4, torch.cat(
        [a - b + c - d, a + b - c - d, a - b - c + d], 1
    ) / 4


def merge(parent, coefficients):
    x, y, q = coefficients.chunk(3, 1)
    cells = torch.cat(
        [
            parent + x + y + q,
            parent - x + y - q,
            parent + x - y - q,
            parent - x - y + q,
        ],
        1,
    )
    # Project to nonnegative elevations while preserving each 2x2 average.
    cells = cells.clamp_min(0)
    cells = cells * (parent / cells.mean(1, keepdim=True).clamp_min(1e-8))
    return F.pixel_shuffle(cells, 2)


def norm(z):
    return 2 * (z / 3776).clamp(0, 1).sqrt() - 1


def condition(m):
    dy, dx = torch.gradient(m, dim=(2, 3))
    return torch.cat(
        [norm(m), torch.tanh(dx / 50), torch.tanh(dy / 50), (m > 0.5).float()], 1
    )


def make_model(size, cfg, device):
    base = size == 240
    channels = 1 if base else 3
    net = UNet(
        in_ch=channels,
        out_ch=channels,
        cond_ch=0 if base else 4,
        base=cfg["width"],
        ch_mult=(1, 2, 2, 4),
        num_res=2,
        use_attn=base,
        grad_ckpt=device.type == "cuda",
    )
    return EDM(net, sigma_data=0.26 if base else 1.0).to(device)


def decode(x, m, scale):
    if m is None:
        return ((x + 1) * 0.5).clamp(0, 1).square() * 3776
    return merge(m, x * scale)


def descriptor(z, task, size):
    if task == "height":
        return torch.cat([z / 500, torch.sigmoid((z - 0.5) * 2)], 1)
    if task == "power":
        h, w = z.shape[-2:]
        win = torch.hann_window(h, device=z.device)[:, None] * torch.hann_window(
            w, device=z.device
        )
        spectrum = torch.fft.rfft2(
            (z - z.mean((2, 3), keepdim=True)) * win, norm="ortho"
        )
        k = torch.hypot(
            torch.fft.fftfreq(h, size, device=z.device)[:, None],
            torch.fft.rfftfreq(w, size, device=z.device),
        )
        bands = []
        for low, high in [(90, 180), (180, 480), (480, 960), (960, 3840)]:
            mask = (k > 1 / high) & (k <= 1 / max(2 * size, low))
            if mask.any():
                bands.append(spectrum[..., mask].abs().square().mean(-1).log1p())
        return torch.stack(bands, -1)
    center = z[:, :, 1:-1, 1:-1]
    nearby = [
        z[:, :, :-2, 1:-1],
        z[:, :, 2:, 1:-1],
        z[:, :, 1:-1, :-2],
        z[:, :, 1:-1, 2:],
    ]
    if task == "lap":
        return (sum(nearby) - 4 * center) / size
    if task == "pit":
        # Local proxy only. Validation measures multi-cell depression fills.
        return F.relu(torch.stack(nearby).amin(0) - center)
    if task == "slope":
        dy, dx = torch.gradient(z, dim=(2, 3))
        return torch.sqrt(dx.square() + dy.square() + 1e-6) / size
    raise ValueError(task)


def loss(model, z, size, scale, task):
    m = cond = None
    if size == 240:
        y = norm(z)
    else:
        m, details = split(z)
        y, cond = details / scale, condition(m)
    sigma = (
        torch.randn(len(z), 1, 1, 1, device=z.device) * model.p_std + model.p_mean
    ).exp()
    noisy = y + torch.randn_like(y) * sigma
    with torch.autocast(
        "cuda",
        enabled=z.is_cuda and torch.cuda.is_bf16_supported(),
        dtype=torch.bfloat16,
    ):
        pred = model.precond(noisy, sigma.flatten(), cond=cond)
    pred = pred.float()
    weight = sigma.reciprocal().square() + 1 / model.sigma_data**2
    total = ((pred - y).square() * weight).mean()
    if task:
        out = decode(pred, m, scale)
        aux = (
            F.smooth_l1_loss(
                descriptor(out, task, size), descriptor(z, task, size), reduction="none"
            )
            .flatten(1)
            .mean(1)
        )
        gate = 1 / (1 + (sigma.flatten() / model.sigma_data) ** 2)
        total = total + 0.05 * (gate * aux).mean()
    return total


@torch.no_grad()
def sample(model, cfg, seed, scale, parent=None):
    device = next(model.parameters()).device
    model.eval()
    if parent is None:
        shape, cond = (1, 1, cfg["base_px"], cfg["base_px"]), None
    else:
        shape, cond = (1, 3, *parent.shape[-2:]), condition(parent)
    with torch.autocast(
        "cuda",
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
        dtype=torch.bfloat16,
    ):
        x = model.sample(
            shape, device, cond=cond, seed=seed, steps=cfg["sampling_steps"]
        )
    return decode(x.float(), parent, scale)
