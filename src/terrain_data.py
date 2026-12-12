"""Build a disk-backed, aligned height pyramid. Input: complete GLO-30 tiles."""

import json
import subprocess
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from preprocess import DST_CRS, compute_master_grid


def prepare(raw, out, grid=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted(Path(raw).glob("*.tif"))
    if not tiles:
        raise ValueError("No GLO-30 tiles")
    for tile in tiles:
        with rasterio.open(tile) as ds:
            if ds.crs.to_epsg() != 4326 or ds.count != 1:
                raise ValueError(f"Unexpected GLO tile: {tile}")
    vrt = out / "source.vrt"
    subprocess.run(
        ["gdalbuildvrt", "-strict", "-overwrite", str(vrt), *map(str, tiles)],
        check=True,
    )
    x, y, w, h = grid or compute_master_grid()
    x0, y0 = np.floor([x / 240, (y - 60 * h) / 240]) * 240
    x1, y1 = np.ceil([(x + 60 * w) / 240, y / 240]) * 240
    options = [
        "-co",
        "TILED=YES",
        "-co",
        "COMPRESS=DEFLATE",
        "-co",
        "BIGTIFF=YES",
        "-co",
        "PREDICTOR=3",
        "-ot",
        "Float32",
    ]
    # The supplied Copernicus tile list omits ocean-only tiles. Keep zero as ocean.
    (out / "ready.json").unlink(missing_ok=True)
    for size in (30, 60, 120, 240):
        source = vrt if size == 30 else out / f"{size // 2}.tif"
        dest = out / f"{size}.tif"
        subprocess.run(
            [
                "gdalwarp",
                "-overwrite",
                "-t_srs",
                DST_CRS,
                "-et",
                "0",
                "-te",
                *map(str, (x0, y0, x1, y1)),
                "-tr",
                str(size),
                str(size),
                "-srcnodata",
                "None",
                "-dstnodata",
                "None",
                "-r",
                "average",
                *options,
                str(source),
                str(dest),
            ],
            check=True,
        )
    (out / "ready.json").write_text(json.dumps([p.name for p in tiles]))


def validate_bands(bands):
    if set(bands) != {"train", "val", "test"} or not all(bands.values()):
        raise ValueError("Need train, val and test bands")
    last = 0
    for lo, hi in sorted(pair for ranges in bands.values() for pair in ranges):
        if not last <= lo < hi <= 1:
            raise ValueError("Invalid or overlapping geographic splits")
        last = hi


class Patches:
    def __init__(self, root, size, cfg):
        self.cfg = cfg
        validate_bands(cfg["bands"])
        self.size = size
        self.ds = rasterio.open(Path(root) / f"{size}.tif")
        self.n = cfg["base_px"] if size == 240 else 2 * cfg["patch"]
        if (
            self.ds.res != (size, size)
            or self.ds.dtypes[0] != "float32"
            or self.ds.crs is None
            or not self.ds.crs.is_projected
            or self.ds.crs.linear_units != "metre"
            or self.ds.height < self.n
        ):
            raise ValueError(f"Invalid {size}m raster")
        # A coarse integral image rejects open sea without decoding high-res tiles.
        # Do not count fractional pixels as full land for the actual land test.
        with rasterio.open(Path(root) / "240.tif") as low:
            if low.bounds != self.ds.bounds or low.crs != self.ds.crs:
                raise ValueError("Misaligned pyramid")
            occupied = low.read(1) > 0
        self.ii = (
            np.pad(occupied, ((1, 0), (1, 0)))
            .cumsum(0, dtype=np.int32)
            .cumsum(1, dtype=np.int32)
        )
        self.ranges = {}
        for split, bands in cfg["bands"].items():
            bounds = [
                (int(np.ceil(a * self.ds.width)), int(b * self.ds.width) - self.n)
                for a, b in bands
            ]
            self.ranges[split] = [(a, b) for a, b in bounds if b >= a]
            if not self.ranges[split]:
                raise ValueError(f"Insufficient width for {split}")

    def draw(self, rng, split):
        n = self.n
        ranges = self.ranges[split]
        for _ in range(500):
            a, b = ranges[rng.integers(len(ranges))]
            x = rng.integers(a, b + 1)
            y = rng.integers(0, self.ds.height - n + 1)
            if self.size < 240:
                x += x % 2
                y -= y % 2
                if x > b:
                    continue
            factor = 240 // self.size
            i, j = y // factor, x // factor
            k, l = (y + n + factor - 1) // factor, (x + n + factor - 1) // factor
            ii = self.ii
            if ii[k, l] - ii[i, l] - ii[k, j] + ii[i, j] == 0:
                continue
            z = self.ds.read(1, window=Window(x, y, n, n), masked=True)
            if np.ma.is_masked(z) or not np.isfinite(z.data).all():
                continue
            arr = np.maximum(z.data, 0)
            frac = np.mean(arr > 0.5)
            lo, hi = self.cfg["land_range"] if self.size == 240 else (0.30, 1.0)
            if lo <= frac <= hi:
                if split == "train":
                    arr = np.rot90(arr, rng.integers(4))
                    if rng.random() < 0.5:
                        arr = arr[:, ::-1]
                return np.ascontiguousarray(arr)
        raise ValueError(
            f"No valid {split} crop at {self.size}m; inspect coverage and bands"
        )
