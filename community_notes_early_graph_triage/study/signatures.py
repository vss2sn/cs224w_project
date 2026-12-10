"""Compatibility keys for resumable study outputs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch_geometric

from community_notes_early_graph_triage.data.identity import cutoff_files, file_digest, identity, read_record, write_record


RELATIONAL_CONFIGS = ((1, 16), (1, 32), (2, 16))
MLP_DEPTHS = (1, 2, 3, 5, 10)
MLP_SELECTION_CAP = 7600
# Deep-MLP learning-rate sensitivity: only the depths that underperformed at 1e-3.
MLP_LR_SENSITIVITY = ((5, 3e-4), (5, 1e-4), (10, 3e-4), (10, 1e-4))


@lru_cache(maxsize=1)
def _implementation() -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = {
        path.relative_to(root).as_posix(): file_digest(path)
        for path in sorted(root.rglob("*.py"))
        if not path.name.startswith("test_") and path.relative_to(root).parts[0] != "report"
    }
    return {
        "code": identity(paths),
        "python": list(sys.version_info[:3]),
        "torch": str(torch.__version__),
        "pyg": torch_geometric.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }


def graph_signature(data_dir: Path) -> str:
    # Some programmatic callers write just the graph and pool. An absent
    # auxiliary file is distinguishable from any present version of it.
    return identity(cutoff_files(data_dir, require=False))


def run_signature(graph: str, kind: str, **settings) -> str:
    return identity({"graph": graph, "kind": kind, "settings": settings, "implementation": _implementation()})


def model_signature(factory) -> str:
    """Include actual layer shapes and non-tensor options without advancing RNG."""
    with torch.random.fork_rng(devices=[]):
        model = factory()
    if not isinstance(model, torch.nn.Module):
        return type(model).__qualname__
    return identity({
        "modules": repr(model),
        "options": [
            {name: getattr(module, name) for name in (
                "hops", "positive_alpha", "shared_positive_alpha", "age_hours", "use_features",
                "mlp_depth", "feature_indices", "n_features",
            ) if hasattr(module, name)}
            for module in model.modules()
        ],
    })


def load_selection(path: Path, signature: str) -> dict | None:
    selection = read_record(path)
    if selection is None or selection.get("run_signature") != signature:
        return None
    if selection.get("status") != "not run" and not isinstance(selection.get("frozen_steps"), int):
        return None
    return selection


def load_mlp_depth_selection(path: Path, signature: str, depths: tuple[int, ...] = MLP_DEPTHS) -> dict | None:
    """Accept a complete or partial per-depth typed-MLP selection record."""
    selection = read_record(path)
    if selection is None or selection.get("run_signature") != signature:
        return None
    if selection.get("status") == "not run":
        return selection
    by_depth = selection.get("depths")
    if not isinstance(by_depth, dict):
        return None
    if selection.get("status") == "done":
        for depth in depths:
            entry = by_depth.get(str(depth))
            if not isinstance(entry, dict) or not isinstance(entry.get("frozen_steps"), int):
                return None
    return selection


def require_selection(path: Path, signature: str, command: str) -> dict:
    selection = load_selection(path, signature)
    if selection is None:
        raise SystemExit(f"missing or incompatible selection {path}; rerun {command}")
    return selection


def publish_selection(path: Path, selection: dict, signature: str) -> None:
    write_record(path, {**selection, "run_signature": signature})
