"""Run telemetry and per-seed summaries."""

from __future__ import annotations

import json
import resource
import time

import numpy as np
import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.study.artifacts import artifact_lock


NEURAL_LIMIT_S = 13.7 * 10
FACTOR_LIMIT_S = 30.1 * 10


def step_unit(batch_size: int | None) -> str:
    return "optimizer_step" if batch_size is None else "epoch"


def summarize_seeds(values: list[float | None], **extra) -> dict:
    """Keep the original five-seed completion and summary rules."""
    arr = np.asarray(values, dtype=float)
    payload = {"values": [None if v is None else float(v) for v in values], **extra}
    if "frozen_steps" in extra and "batch_size" in extra:
        payload["step_unit"] = step_unit(extra["batch_size"])
    if len(values) == 5 and all(v is not None for v in values):
        payload.update(
            {
                "status": "done",
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        )
    elif len(values) == 0:
        payload["status"] = "not run"
    else:
        payload["status"] = "incomplete"
    return payload


def recall_at_one_percent(report: dict) -> float:
    return float(report["holdout"]["at_frac"]["0.01"]["recall"])


def peak_memory() -> dict:
    gpu = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    return {"peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "peak_gpu_bytes": gpu}


def record_timing_stop(family: str, seed: int, wall: float, limit: float, projection: str) -> None:
    path = results_root() / "timing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(path.parent):
        current = json.loads(path.read_text()) if path.exists() else {"stops": []}
        current["stops"].append({
            "family": family,
            "seed": seed,
            "wall_seconds": wall,
            "limit_seconds": limit,
            "projection": projection,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        write_json(path, current)
    print(f"timing stop {family} seed {seed} wall {wall:.1f}s limit {limit:.1f}s", flush=True)
