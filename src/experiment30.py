"""Run a 30 m cascade search with a persistent, estimated compute budget (Linux)."""

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml


def atomic(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, path)


def check(cfg, rate, spent):
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(spent) or spent < 0:
        raise ValueError("Invalid hourly rate or prior spend")
    if not 1000 <= cfg["reserve_yen"] < cfg["budget_yen"] <= 10000:
        raise ValueError("Budget must be <=10000 JPY with at least 1000 JPY reserved")
    for key in (
        "base_px",
        "width",
        "patch",
        "batch",
        "accumulate",
        "base_updates",
        "detail_updates",
        "checkpoint_every",
        "trial_updates",
        "islands",
        "island_candidates",
        "validation_samples",
        "sampling_steps",
    ):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key)
    if (
        not 0 <= cfg["trials"] <= 5
        or cfg["sampling_steps"] < 2
        or cfg["islands"] > cfg["island_candidates"]
    ):
        raise ValueError("Invalid trial or sample counts")
    if any(cfg[k] % 8 or cfg[k] < 16 for k in ("base_px", "patch")):
        raise ValueError("base_px and patch must be multiples of eight, >=16")


def execute(phase, out, state, ceiling, lock_fd=None):
    ledger = out / "ledger.json"
    start = state["spent"]
    rate = state["spec"]["rate"]
    seconds = math.floor((ceiling - start) * 3600 / rate)
    if seconds < 1:
        return False
    # Precharge the entire allowance. A crash cannot refund unobserved time.
    state["before_phase"] = start
    state["spent"] = ceiling
    state["active"] = phase
    atomic(ledger, state)
    t0 = time.monotonic()
    child = subprocess.Popen(
        [sys.executable, __file__, "_worker", phase, str(out), str(seconds)],
        pass_fds=() if lock_fd is None else (lock_fd,),
    )
    try:
        code = child.wait(timeout=max(0, seconds - (time.monotonic() - t0)))
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        code = -signal.SIGALRM
    except BaseException:
        child.kill()
        child.wait()
        raise
    finally:
        state["spent"] = min(ceiling, start + rate * (time.monotonic() - t0) / 3600)
        state.pop("active", None)
        state.pop("before_phase", None)
        atomic(ledger, state)
    if code not in (0, -signal.SIGALRM):
        raise RuntimeError(f"{phase} failed, exit {code}; retained checkpoints")
    return code == 0


def launch(args, cfg):
    check(cfg, args.yen_hour, args.spent)
    root, out = args.data.resolve(), args.out.resolve()
    files = [root / "ready.json"] + [root / f"{n}.tif" for n in (30, 60, 120, 240)]
    spec = {
        "cfg": cfg,
        "rate": args.yen_hour,
        "data": str(root),
        "device": args.device,
        "inputs": [[f.stat().st_size, f.stat().st_mtime_ns] for f in files],
    }
    limit = cfg["budget_yen"] - cfg["reserve_yen"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = out / "ledger.json"
        if ledger.exists():
            state = json.loads(ledger.read_text())
            if state["spec"] != spec:
                raise ValueError(
                    "Run settings/data changed. Do not reuse this experiment."
                )
            if state.get("active"):
                if not args.reconcile or args.spent <= state["before_phase"]:
                    raise RuntimeError(
                        "After abrupt shutdown use --reconcile --spent TOTAL based on provider billing"
                    )
                state["spent"] = args.spent
                state.pop("before_phase")
                state.pop("active")
            state["spent"] = max(args.spent, state["spent"])
        else:
            if any(p.name != "lock" for p in out.iterdir()):
                raise ValueError("Output is not empty")
            state = {"spec": spec, "spent": args.spent, "done": []}
        atomic(ledger, state)
        for phase, cap in [
            ("baseline", 3000),
            ("search", 7000),
            ("refine", 8500),
            ("final", 9000),
        ]:
            if phase in state["done"] or "final" in state["done"]:
                continue
            ceiling = min(cap * limit / 9000, limit)
            print(
                phase,
                "estimated spend",
                round(state["spent"], 2),
                "ceiling",
                ceiling,
                flush=True,
            )
            if phase == "refine" and "search" not in state["done"]:
                continue
            if execute(phase, out, state, ceiling, lock.fileno()):
                state["done"].append(phase)
                atomic(ledger, state)
            elif phase in ("baseline", "final"):
                raise SystemExit(
                    f"Budget exhausted during {phase}. Checkpoints retained."
                )
        print(
            "Done. Estimated JPY",
            round(state["spent"], 2),
            "Stop the cloud instance separately.",
        )


def main():
    if sys.argv[1:2] == ["_worker"]:
        _, _, phase, folder, seconds = sys.argv
        signal.alarm(int(seconds))
        from terrain_worker import run

        out = Path(folder)
        run(phase, json.loads((out / "ledger.json").read_text())["spec"], out)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "prepare", "run"])
    parser.add_argument("--config", type=Path, default=Path("configs/terrain30.yaml"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--data", type=Path, default=Path("data/pyramid30"))
    parser.add_argument("--out", type=Path, default=Path("runs30/main"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--reconcile",
        action="store_true",
        help="After crash only, use verified cumulative provider spend",
    )
    parser.add_argument("--yen-hour", type=float, help="All-in conservative JPY/hour")
    parser.add_argument(
        "--spent", type=float, default=0, help="Cumulative spend to date in yen"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        from terrain_data import prepare

        if args.data.exists() and any(args.data.iterdir()):
            parser.error("Choose an empty data directory")
        prepare(args.raw, args.data)
        return
    if args.yen_hour is None:
        parser.error("--yen-hour is required")
    cfg = yaml.safe_load(args.config.read_text())
    check(cfg, args.yen_hour, args.spent)
    if args.action == "plan":
        remaining = max(0, cfg["budget_yen"] - cfg["reserve_yen"] - args.spent)
        print(f"Compute allowance {remaining} JPY, {remaining / args.yen_hour:.2f} h")
    else:
        launch(args, cfg)


if __name__ == "__main__":
    main()
