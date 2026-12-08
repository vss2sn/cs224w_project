"""Read a saved cutoff graph and its corresponding note pool."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.data.build_windows import check_october_remap
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, cutoff_files, read_record

RELATION_VALUES = {"helpful": 1.0, "somewhat_helpful": 0.5, "not_helpful": 0.0}


def load_graph(directory: Path) -> dict:
    """Load the PyG graph and ID lists from a trusted local cutoff bundle."""
    check_october_remap(directory)
    _check_receipt(directory)
    blob = torch.load(directory / "hetero_graph.pt", weights_only=False)
    check_october_remap(directory, blob=blob)
    return blob


def load_pool(directory: Path) -> pd.DataFrame:
    check_october_remap(directory)
    _check_receipt(directory)
    pool = pd.read_parquet(directory / "pool.parquet")
    pool["note_id"] = pool["note_id"].astype(str)
    return pool


def _check_receipt(directory: Path) -> None:
    path = directory / CUTOFF_RECORD
    if path.exists():
        record = read_record(path) or {}
        if record.get("files") != cutoff_files(directory, require=False):
            raise RuntimeError(f"cutoff artifacts no longer match their input receipt; rerun build_windows ({directory})")


def load_cutoff(directory: Path) -> tuple[HeteroData, list[str], pd.DataFrame]:
    blob = load_graph(directory)
    return blob["graph"], blob["note_ids"], load_pool(directory)


def holdout_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """Select the queued holdout rows without changing their order."""
    return pool.loc[pool["split"] == "holdout"].reset_index(drop=True)


def rating_edges(data: HeteroData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return forward rater IDs, note IDs, and ratings in relation/edge order."""
    us, ns, vs = [], [], []
    for relation, value in RELATION_VALUES.items():
        edge_index = data["rater", relation, "note"].edge_index.cpu().numpy()
        if edge_index.size == 0:
            continue
        us.append(edge_index[0].astype(np.int64))
        ns.append(edge_index[1].astype(np.int64))
        vs.append(np.full(edge_index.shape[1], value, dtype=np.float64))
    if not us:
        empty = np.array([], dtype=np.int64)
        return empty, empty, np.array([], dtype=np.float64)
    return np.concatenate(us), np.concatenate(ns), np.concatenate(vs)
