"""Training/evaluation worker invoked by experiment30.py."""

import json
import os

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from scipy import ndimage as nd

from edm import EMA
from terrain_data import Patches
from terrain_model import loss, make_model, sample, split
from terrain_score import compare, features, improves, next_trial

STAGES = (240, 120, 60, 30)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def tensor(arr, device):
    return torch.from_numpy(np.stack(arr))[:, None].to(device)


def restore(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def train(cfg, patches, dest, device, seed, task, source, updates):
    size = patches.size
    torch.manual_seed(seed)
    model = make_model(size, cfg, device)
    checkpoint = restore(dest, device) if dest.exists() else None
    step = 0
    if checkpoint or source:
        ck = checkpoint or restore(source, device)
        model.net.load_state_dict(ck["net" if checkpoint else "ema"])
        scale = ck["scale"]
    elif size == 240:
        scale = None
    else:
        rng = np.random.default_rng(seed)
        _, h = split(tensor([patches.draw(rng, "train") for _ in range(16)], device))
        scale = h.square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(0.01)
    ema = EMA(model.net, cfg["ema"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"] * (0.3 if source else 1))
    if checkpoint:
        step = checkpoint["step"]
        ema.shadow = checkpoint["ema"]
        opt.load_state_dict(checkpoint["opt"])
    if checkpoint or source:
        del ck
    del checkpoint
    for i in range(step, updates):
        rng = np.random.default_rng([seed, i])
        torch.manual_seed(seed * 1000000 + i)
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg["accumulate"]):
            z = tensor(
                [patches.draw(rng, "train") for _ in range(cfg["batch"])], device
            )
            value = loss(model, z, size, scale, task)
            (value / cfg["accumulate"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        ema.update(model.net)
        if (i + 1) % cfg["checkpoint_every"] == 0 or i + 1 == updates:
            save(
                dest,
                {
                    "net": model.net.state_dict(),
                    "ema": ema.shadow,
                    "opt": opt.state_dict(),
                    "scale": scale,
                    "step": i + 1,
                    "size": size,
                    "task": task,
                },
            )
            print(dest.name, i + 1, float(value.detach()), flush=True)


def load_stage(cfg, path, device):
    ck = restore(path, "cpu")
    model = make_model(ck["size"], cfg, device)
    model.net.load_state_dict(ck["ema"])
    return model, None if ck["scale"] is None else ck["scale"].to(device)


def evaluate(cfg, patches, path, device, split_name):
    size = patches.size
    seed = cfg["seed"] + size * 1000 + (500000 if split_name == "test" else 0)
    rng = np.random.default_rng(seed)
    model, scale = load_stage(cfg, path, device)
    real, fake = [], []
    for i in range(cfg["validation_samples"]):
        target = patches.draw(rng, split_name)
        parent = None if size == 240 else split(tensor([target], device))[0]
        pred = sample(model, cfg, seed + i, scale, parent)[0, 0].cpu().numpy()
        real.append(features(target, size))
        fake.append(features(pred, size))
    return {**compare(real, fake), "real": real, "fake": fake}


def optimize(cfg, root, out, device, phase):
    for size in STAGES:
        path = out / f"best-{size}.json"
        state = json.loads(path.read_text()) if path.exists() else {"runs": []}
        patches = Patches(root, size, cfg)
        try:
            count = {
                "baseline": 1,
                "search": 1 + cfg["trials"],
                "refine": 2 + cfg["trials"],
            }[phase]
            while len(state["runs"]) < count:
                idx = len(state["runs"])
                best = state.get("best")
                if not idx:
                    task = None
                    steps = cfg["base_updates" if size == 240 else "detail_updates"]
                else:
                    task = next_trial(best, [r["task"] for r in state["runs"]])
                    if phase == "refine":
                        task = best["task"]
                    steps = cfg["trial_updates"]
                name = f"stage-{size}-{idx}.pt"
                source = out / best["name"] if best else None
                train(
                    cfg,
                    patches,
                    out / name,
                    device,
                    cfg["seed"] + size + idx,
                    task,
                    source,
                    steps,
                )
                metrics = evaluate(cfg, patches, out / name, device, "val")
                save(out / f"val-{size}-{idx}.json", metrics)
                result = {k: metrics[k] for k in ("score", "gaps", "failed")}
                result.update(name=name, task=task)
                accepted = best is None or improves(best, result)
                state["runs"].append(dict(result, accepted=accepted))
                if accepted:
                    state["best"] = result
                save(path, state)
                print(
                    size,
                    task,
                    result["score"],
                    "accepted" if accepted else "rejected",
                    flush=True,
                )
                if not accepted:
                    (out / name).unlink()
        finally:
            patches.ds.close()


def largest(z, res):
    ids, _n = nd.label(z > 0.5)
    sizes = np.bincount(ids.ravel())[1:]
    return float(sizes.max(initial=0) * res**2 / 1e6)


def generated_windows(z, cfg, seed):
    """Report full-cascade drift separately from teacher-conditioned validation."""
    rng = np.random.default_rng(seed)
    n = cfg["patch"] * 2
    values = []
    if n <= len(z):
        for _ in range(500):
            y, x = rng.integers(0, len(z) - n + 1, 2)
            region = z[y : y + n, x : x + n]
            if np.mean(region > 0.5) >= 0.30:
                values.append(features(region, 30))
            if len(values) == cfg["validation_samples"]:
                break
    return values


def finish(cfg, root, out, device):
    winners = {}
    holdout = {}
    for size in STAGES:
        best = json.loads((out / f"best-{size}.json").read_text())["best"]
        if best["failed"] >= 1:
            raise RuntimeError(f"No valid predictions at {size}m; see validation logs")
        winners[size] = best["name"]
        patches = Patches(root, size, cfg)
        try:
            holdout[size] = evaluate(cfg, patches, out / winners[size], device, "test")
        finally:
            patches.ds.close()
    save(out / "holdout.json", holdout)
    seed = cfg["seed"] + 1000000
    model, scale = load_stage(cfg, out / winners[240], device)
    candidates = []
    for i in range(cfg["island_candidates"]):
        z = sample(model, cfg, seed + i, scale)[0, 0].cpu().numpy()
        candidates.append((abs(largest(z, 240) - cfg["target_km2"]), seed + i, z))
    del model
    records = []
    for _, s, z in sorted(candidates)[: cfg["islands"]]:
        record = {"seed": s, "stages": {}}
        for size in STAGES:
            if size != 240:
                model, scale = load_stage(cfg, out / winners[size], device)
                z = (
                    sample(model, cfg, s + size * 10000, scale, tensor([z], device))[
                        0, 0
                    ]
                    .cpu()
                    .numpy()
                )
                del model
            if not np.isfinite(z).all():
                raise RuntimeError("Invalid elevation")
            filename = f"island-{s}-{size}m.tif"
            half = len(z) * size / 2
            with rasterio.open(
                out / filename,
                "w",
                driver="GTiff",
                width=len(z),
                height=len(z),
                count=1,
                dtype="float32",
                compress="deflate",
                tiled=True,
                transform=from_origin(-half, half, size, size),
            ) as ds:
                ds.write(z, 1)
                ds.update_tags(grid="fictional local metres", units="m")
            record["stages"][size] = {
                "file": filename,
                "main_km2": largest(z, size),
                "land_km2": float((z > 0.5).sum() * size**2 / 1e6),
            }
        windows = generated_windows(z, cfg, s)
        record["cascade30"] = compare(holdout[30]["real"], windows) if windows else None
        record["sample_count"] = len(windows)
        record["touches_edge"] = bool(
            (z[[0, -1], :] > 0.5).any() or (z[:, [0, -1]] > 0.5).any()
        )
        record["area_in_range"] = (
            abs(largest(z, 30) - cfg["target_km2"]) <= cfg["target_km2"] * 0.2
        )
        records.append(record)
    save(
        out / "manifest.json",
        {
            "winners": winners,
            "islands": records,
            "candidate_areas": [largest(z, 240) for _, _, z in candidates],
        },
    )


def run(phase, spec, out):
    cfg = spec["cfg"]
    device = torch.device(spec["device"])
    if device.type == "cpu":
        torch.set_num_threads(1)
    if phase == "final":
        finish(cfg, spec["data"], out, device)
    else:
        optimize(cfg, spec["data"], out, device, phase)
