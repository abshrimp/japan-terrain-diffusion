import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiment30 import check, execute
from terrain_data import validate_bands
from terrain_model import descriptor, merge, split
from terrain_score import compare, curvature, features, improves, next_trial


def fixture(root):
    cfg = yaml.safe_load((ROOT / "configs/terrain30.yaml").read_text())
    cfg.update(
        base_px=32,
        patch=16,
        width=8,
        batch=1,
        accumulate=1,
        base_updates=1,
        detail_updates=1,
        trial_updates=1,
        trials=1,
        sampling_steps=4,
        checkpoint_every=1,
        validation_samples=1,
        islands=1,
        island_candidates=2,
        land_range=[0.1, 0.9],
    )
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    (root / "ready.json").write_text("[]")
    y, x = np.mgrid[:512, :2048]
    z = np.maximum(0, 100 * np.sin(x / 24) + 40 * np.sin(y / 40)).astype("f")
    for n in (30, 60, 120, 240):
        h, w = z.shape
        with rasterio.open(
            root / f"{n}.tif",
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            crs="EPSG:32653",
            dtype="float32",
            transform=rasterio.transform.from_origin(0, 50000, n, n),
        ) as ds:
            ds.write(z, 1)
        z = z.reshape(h // 2, 2, w // 2, 2).mean((1, 3))


class Tests(unittest.TestCase):
    def test_haar(self):
        z = torch.rand(2, 1, 64, 64) * 3000
        m, h = split(z)
        torch.testing.assert_close(merge(m, h), z, atol=0.001, rtol=1e-5)
        out = merge(m, h * 10)
        self.assertTrue((out >= 0).all())
        torch.testing.assert_close(split(out)[0], m)
        for task in ["slope", "lap", "power", "height", "pit"]:
            a = z.clone().requires_grad_()
            descriptor(a, task, 30).mean().backward()
            self.assertTrue(a.grad.isfinite().all())

    def test_stats(self):
        z = np.ones((64, 64), dtype="f") * 20
        z[20:24, 20:24] = 5
        v = features(z, 30)
        self.assertGreater(v["pit"], 0)
        self.assertEqual(compare([v], [v])["score"], 0)
        self.assertGreater(compare([v], [None])["score"], 0)
        old = {"score": 1, "gaps": {"fill": 1, "slope": 0.5}, "failed": 0}
        self.assertEqual(next_trial(old, []), "pit")
        self.assertFalse(
            improves(old, {"score": 0.8, "gaps": {"fill": 2}, "failed": 0})
        )
        self.assertTrue(
            improves(old, {"score": 0.8, "gaps": {"fill": 0.8}, "failed": 0})
        )

    def test_curvature(self):
        y, x = np.mgrid[-10:11, -10:11] * 30.0
        z = 500 + x * 0.25 + 0.001 * (x * x + y * y)
        prof, plan = curvature(z, 30, z > 0)
        self.assertTrue((prof < 0).all() and (plan < 0).all() and prof.size > 0)
        prof, plan = curvature(1000 - z, 30, z > 0)
        self.assertTrue((prof > 0).all() and (plan > 0).all())

    def test_timeout(self):
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as d,
            patch("experiment30.subprocess.Popen") as launch,
        ):
            child = launch.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired("trial", 1), -9]
            state = {"spent": 0, "spec": {"rate": 3600}}
            self.assertFalse(execute("baseline", Path(d), state, 1))
            child.kill.assert_called_once()
            self.assertNotIn("active", state)

    def test_guard(self):
        cfg = yaml.safe_load((ROOT / "configs/terrain30.yaml").read_text())
        for bad in [0, -2, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                check(cfg, bad, 0)
        with self.assertRaises(ValueError):
            validate_bands(
                {"train": [[0, 0.5]], "val": [[0.4, 0.6]], "test": [[0.6, 1]]}
            )
        with tempfile.TemporaryDirectory() as d:
            state = {"spent": 9000, "spec": {"rate": 100}}
            self.assertFalse(execute("baseline", Path(d), state, 9000))

    def test_cpu_cascade(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            fixture(path)
            out = path / "run"
            cmd = [
                sys.executable,
                str(ROOT / "src/experiment30.py"),
                "run",
                "--yen-hour",
                "120",
                "--out",
                str(out),
                "--data",
                d,
                "--device",
                "cpu",
                "--config",
                str(path / "config.yaml"),
            ]
            subprocess.run(cmd, check=True)
            ledger = (out / "ledger.json").read_text()
            subprocess.run(cmd, check=True)
            self.assertEqual(ledger, (out / "ledger.json").read_text())
            result = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(result["winners"]), 4)
            for n in (30, 60, 120, 240):
                state = json.loads((out / f"best-{n}.json").read_text())
                self.assertEqual(len(state["runs"]), 3)
                self.assertTrue((out / state["best"]["name"]).exists())
            with rasterio.open(next(out.glob("*-30m.tif"))) as ds:
                self.assertEqual(ds.shape, (256, 256))
                self.assertEqual(ds.res, (30, 30))
                self.assertTrue(np.isfinite(ds.read(1)).all())


if __name__ == "__main__":
    unittest.main()
