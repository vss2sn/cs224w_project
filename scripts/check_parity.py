"""Capture and compare loaded artifacts from two revisions on one CPU backend."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL, SOMEWHAT_HELPFUL
from community_notes_early_graph_triage.data.cutoffs import write_cutoff
from community_notes_early_graph_triage.data.labels import CRH, CRNH, HOUR_MS, NMR
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.relational import RelationalEncoder
from community_notes_early_graph_triage.paths import graph_dir, ms, result_dir
from community_notes_early_graph_triage.report.assemble import dropped_counts, matched
from community_notes_early_graph_triage.report.camps import camps
from community_notes_early_graph_triage.study.fit import _load, _prepare, fit_steps, score_holdout
from community_notes_early_graph_triage.study.run_queue import run_factors, score_baselines
from community_notes_early_graph_triage.study.signatures import graph_signature
from community_notes_early_graph_triage.study.smoke import main as smoke

WINDOW = "2026-07-01"
CUTOFF = 12
VOLATILE = {"git_head", "cn_sha256", "run_signature", "artifact_sha256", "wall_seconds", "peak_rss_kb", "peak_gpu_bytes"}


def fixture(destination: Path) -> None:
    os.environ["DATA_ROOT"] = str(destination / "data")
    aug = ms("2026-08-01")
    sep = ms("2026-09-01")
    dates = [aug - 100 * HOUR_MS] * 3 + [aug] * 2 + [sep] * 24
    states = [CRH, CRNH, NMR, CRH, CRNH, CRH, CRNH, NMR, CRH] + [CRH, CRNH] * 10
    ids = list("abc") + ["aug-pos", "aug-neg"] + list("defg") + [f"h{i}" for i in range(20)]
    exits = [24, 25, None, 25, 26, 26, 28, None, 10] + [29] * 20
    status = pd.DataFrame({
        "noteId": ids,
        "createdAtMillis": dates,
        "firstNonNMRStatus": states,
        "currentStatus": states,
        "timestampMillisOfFirstNonNMRStatus": [
            None if exit_h is None else created + exit_h * HOUR_MS
            for created, exit_h in zip(dates, exits)
        ],
    })
    ratings = pd.DataFrame(
        [
            (note, rater, created + hour * HOUR_MS, kind)
            for note, created in zip(ids, dates)
            if note != "f"
            for rater, hour, kind in [
                ("u", 1, HELPFUL), ("v", 2, SOMEWHAT_HELPFUL),
                ("w", 3, NOT_HELPFUL), ("u", 4, NOT_HELPFUL), ("u", 13, HELPFUL),
            ]
            if not (note in ("b", "d") and rater == "w")
        ],
        columns=["note_id", "rater_id", "rating_ms", "helpfulness"],
    )
    graph = graph_dir(WINDOW, CUTOFF)
    write_json(destination / "cutoff.json", write_cutoff(ratings, status, CUTOFF, "2026-09-01", graph))
    for mode in ("full", "batch"):
        for name, factory in (
            ("G", lambda: TypedEncoder(3)),
            ("R", lambda: RelationalEncoder(3, hops=2)),
        ):
            fitted = fit_steps(
                graph, factory, 7, 2, aug, None if mode == "full" else 1,
                eval_from_ms=aug, eval_before_ms=sep, eval_every=1,
            )
            write_json(destination / mode / name / "loss.json", {
                "loss": fitted["final_loss"], "dev": fitted["dev_loss"],
            })
            score_holdout(fitted, sep, destination / mode / name / "seed_0.json")
    smoke()


def december(previous_results: Path) -> None:
    data_dir = graph_dir(WINDOW, CUTOFF)
    data, note_ids, pool = _load(data_dir)
    sep = ms("2026-09-01")
    _, fit_degree, loss_degree, _, _ = _prepare(data, pool, note_ids, sep)
    selection = json.loads((previous_results / "selection_R.json").read_text())
    source = previous_results / WINDOW / f"cutoff_{CUTOFF}"
    n_raters = int(data["rater"].num_nodes)
    for name, model in (
        ("G", TypedEncoder(n_raters)),
        ("R", RelationalEncoder(n_raters, width=int(selection["width"]), hops=int(selection["hops"]))),
    ):
        checkpoint = torch.load(source / name / "seed_0.pt", map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        model.load_state_dict(state)
        score_holdout({
            "data": data, "note_ids": note_ids, "pool": pool, "device": torch.device("cpu"),
            "model": model, "fit_degree": fit_degree, "loss_degree": loss_degree,
            "state_dict": state, "steps": checkpoint["steps"], "seed": checkpoint["seed"],
            "batch_size": None, "wall_seconds": 0.0, "peak_rss_kb": 0, "peak_gpu_bytes": 0,
            "train_before_ms": sep,
            "graph_signature": graph_signature(data_dir),
        }, sep, result_dir(WINDOW, CUTOFF) / name / "seed_0.json")


def normalized(value):
    if isinstance(value, dict):
        return {key: normalized(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, list):
        return [normalized(item) for item in value]
    return value


def compare_values(before, after):
    if isinstance(before, HeteroData):
        assert isinstance(after, HeteroData)
        assert before.node_types == after.node_types and before.edge_types == after.edge_types
        compare_values(before.to_dict(), after.to_dict())
    elif isinstance(before, dict):
        assert isinstance(after, dict) and list(before) == list(after)
        for key in before:
            compare_values(before[key], after[key])
    elif isinstance(before, list):
        assert isinstance(after, list) and len(before) == len(after)
        for left, right in zip(before, after):
            compare_values(left, right)
    elif isinstance(before, torch.Tensor):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    else:
        assert type(before) is type(after) and before == after


def compare(before: Path, after: Path) -> None:
    for root in (before, after):
        if not root.is_dir():
            raise ValueError(f"capture directory does not exist: {root}")
    files = sorted(path.relative_to(before) for path in before.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"capture directory has no artifacts: {before}")
    assert files == sorted(path.relative_to(after) for path in after.rglob("*") if path.is_file())
    for path in files:
        left, right = before / path, after / path
        try:
            if path.suffix == ".json":
                compare_values(normalized(json.loads(left.read_text())), normalized(json.loads(right.read_text())))
            elif path.suffix == ".parquet":
                pd.testing.assert_frame_equal(pd.read_parquet(left), pd.read_parquet(right), check_exact=True)
            elif path.suffix == ".pt":
                compare_values(
                    torch.load(left, map_location="cpu", weights_only=False),
                    torch.load(right, map_location="cpu", weights_only=False),
                )
            elif path.suffix == ".npz":
                with np.load(left) as first, np.load(right) as second:
                    assert first.files == second.files
                    for key in first.files:
                        np.testing.assert_array_equal(first[key], second[key], strict=True)
            else:
                raise ValueError(f"unhandled artifact: {path}")
        except AssertionError as error:
            raise AssertionError(f"parity mismatch in {path}") from error
    print(f"Exact parity: {len(files)} artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    capture = actions.add_parser("capture")
    capture.add_argument("output", type=Path)
    capture.add_argument("--december-results", type=Path)
    diff = actions.add_parser("compare")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.before, args.after)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    os.environ["RESULTS_ROOT"] = str(args.output / "results")
    if args.december_results:
        december(args.december_results)
    else:
        fixture(args.output)
    score_baselines(WINDOW, CUTOFF)
    if not args.december_results:
        run_factors(WINDOW, CUTOFF, "2026-09-01", extras=True)
        camps(dev_start=None, dev_end=None)
    matched()
    dropped_counts()


if __name__ == "__main__":
    main()
