"""Distribution diagnostics for the 30 m cascade. No pixel-aligned error required."""

import numpy as np
from scipy import ndimage as nd
from scipy.stats import wasserstein_distance
from skimage.morphology import reconstruction


def curvature(z, res, land):
    """Least squares quadratic patch; positive is convex, units 1/m."""
    y, x = np.mgrid[-2:3, -2:3]
    design = np.stack([np.ones_like(x), x, y, x * x / 2, x * y, y * y / 2], axis=-1)
    weights = np.linalg.pinv(design.reshape(25, 6))[1:].reshape(5, 5, 5)
    p, q, r, s, t = [nd.correlate(z, k) / res for k in weights]
    g = p * p + q * q
    valid = (g > np.tan(np.deg2rad(1)) ** 2) & nd.binary_erosion(land, np.ones((5, 5)))
    g = np.maximum(g, 1e-6)
    profile = -(r * p * p + 2 * s * p * q + t * q * q) / (res * g * (1 + g) ** 1.5)
    plan = -(r * q * q - 2 * s * p * q + t * p * p) / (res * g**1.5)
    return profile[valid], plan[valid]


def features(z, res):
    z = np.asarray(z, dtype=np.float32)
    land = z > 0.5
    n = int(land.sum())
    interior = nd.binary_erosion(land, structure=np.ones((3, 3)))
    if not np.isfinite(z).all() or interior.sum() < 16:
        return None
    dy, dx = np.gradient(z, res)
    angle = np.degrees(np.arctan(np.hypot(dx, dy)))
    # Laplacian is a curvature proxy, not directional profile curvature.
    lap = nd.laplace(z) / res**2
    labels, _ = nd.label((angle < 2) & interior)
    flat = np.bincount(labels.ravel())[1:].max(initial=0) / n
    seed = z.copy()
    seed[1:-1, 1:-1] = z.max()
    seed[~land] = z[~land]
    fill = reconstruction(seed, z, method="erosion") - z
    area = n * res**2 / 1e6
    values = {
        "land": land.mean(),
        "flat": flat,
        "pit": float((fill[land] > 1).mean()),
        "fill_m": fill[land].mean(),
        "steep": (angle[interior] >= 30).mean(),
        "area_km2": area,
    }
    profile, plan = curvature(z, res, land)
    values["flat_excluded"] = 1 - len(profile) / n
    for key, arr in (
        ("profile", profile if len(profile) else [0.0]),
        ("plan", plan if len(plan) else [0.0]),
        ("height", z[land]),
        ("slope", angle[interior]),
        ("lap", lap[interior]),
    ):
        for p, v in zip((10, 50, 90, 99), np.percentile(arr, [10, 50, 90, 99])):
            values[f"{key}_{p}"] = v
    # Detrend and taper both sea and land boundaries. Frequencies in cycles/m.
    dist = nd.distance_transform_edt(interior)
    win = np.minimum(dist / 5, 1) * np.outer(np.hanning(len(z)), np.hanning(z.shape[1]))
    spectrum = abs(np.fft.rfft2((z - z[land].mean()) * win)) ** 2 / max(
        1e-9, (win**2).sum()
    )
    k = np.hypot(np.fft.fftfreq(len(z), res)[:, None], np.fft.rfftfreq(z.shape[1], res))
    for lo, hi in [(90, 180), (180, 480), (480, 960), (960, 3840)]:
        band = (k > 1 / hi) & (k <= 1 / max(lo, 2 * res))
        if band.sum() >= 4:
            values[f"power_{max(lo, 2 * res)}"] = np.log(1e-8 + spectrum[band].mean())
    return {k: float(v) for k, v in values.items()}


def compare(real, fake):
    if not real or not fake or any(r is None for r in real):
        raise ValueError("Invalid reference set")
    good = [r for r in fake if r is not None]
    failed = 1 - len(good) / len(fake)
    if not good:
        return {"score": 1e6, "failed": 1.0, "gaps": {"height": 1e6}}
    floors = {
        "land": 0.03,
        "flat": 0.02,
        "pit": 0.01,
        "fill": 0.2,
        "steep": 0.03,
        "height": 10.0,
        "slope": 1.0,
        "lap": 0.0001,
        "profile": 0.0001,
        "plan": 0.001,
        "power": 0.15,
    }
    distances = {}
    for key in real[0]:
        if key == "area_km2":
            continue
        group = key.split("_")[0]
        a = [r[key] for r in real]
        b = [r[key] for r in good]
        gap = wasserstein_distance(a, b) / max(floors[group], np.std(a))
        distances.setdefault(group, []).append(gap)
    gaps = {k: float(np.mean(v)) for k, v in distances.items()}
    return {
        "score": float(np.mean(list(gaps.values())) + 10 * failed),
        "failed": failed,
        "gaps": gaps,
    }


def next_trial(result, used):
    mapping = {
        "height": "height",
        "land": "height",
        "flat": "slope",
        "steep": "slope",
        "slope": "slope",
        "lap": "lap",
        "profile": "lap",
        "plan": "lap",
        "power": "power",
        "fill": "pit",
        "pit": "pit",
    }
    for key in sorted(result["gaps"], key=result["gaps"].get, reverse=True):
        if mapping[key] not in used:
            return mapping[key]
    return None


def improves(old, new):
    return (
        new["failed"] <= old["failed"]
        and new["score"] < 0.99 * old["score"]
        and all(v <= 1.25 * old["gaps"].get(k, 0) + 0.2 for k, v in new["gaps"].items())
    )
