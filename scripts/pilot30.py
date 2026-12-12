"""Reproduce a reduced 4-stage CPU run on GLO-30 tile N35 E135."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from download_dem import download_one
from terrain_data import prepare


def main():
    folder = root / "data" / "pilot30"
    raw = folder / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    data = folder / "pyramid"
    if not (data / "ready.json").exists():
        _, status, _ = download_one("Copernicus_DSM_COG_10_N35_00_E135_00_DEM", raw)
        if status not in ("ok", "skip"):
            raise RuntimeError(status)
        # Interior of tile in the Japan Lambert projection, in 60 m pixels.
        prepare(raw, data, grid=(-177600, -223200, 1360, 1680))
    cfg = yaml.safe_load((root / "configs/terrain30.yaml").read_text())
    cfg.update(
        base_px=32,
        patch=32,
        width=8,
        batch=2,
        accumulate=1,
        base_updates=120,
        detail_updates=80,
        trial_updates=25,
        trials=1,
        sampling_steps=8,
        checkpoint_every=40,
        validation_samples=4,
        ema=0.95,
        islands=1,
        island_candidates=3,
        land_range=[0.05, 1.0],
        target_km2=35,
        lr=0.0005,
    )
    config = folder / "pilot.yaml"
    config.write_text(yaml.safe_dump(cfg))
    # The rate here simulates the budget guard; this does not rent any hardware.
    subprocess.run(
        [
            sys.executable,
            str(root / "src/experiment30.py"),
            "run",
            "--device",
            "cpu",
            "--config",
            str(config),
            "--data",
            str(data),
            "--out",
            str(root / "runs30" / "pilot"),
            "--yen-hour",
            "120",
        ],
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        check=True,
    )


if __name__ == "__main__":
    main()
