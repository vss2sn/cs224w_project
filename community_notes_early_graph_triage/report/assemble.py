"""Matched groups, camp grid, replay, and October transfer scores.

These commands read finished score files. They do not refit a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import HOUR_MS
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_graph, load_pool, rating_edges
from community_notes_early_graph_triage.data.identity import verify_cutoff_sources
from community_notes_early_graph_triage.data.labels import DROPPED, load_status
from community_notes_early_graph_triage.data.score_files import load_aligned_scores as _aligned
from community_notes_early_graph_triage.report.matched import kept_groups, method_group_stats, pooled, size_weighted, tie_statistics
from community_notes_early_graph_triage.metrics import draw_tie_keys, outcome_targets, tie_capture, write_json
from community_notes_early_graph_triage.paths import graph_dir, result_dir as _out, snapshot_dir
from community_notes_early_graph_triage.study.archive_map import (
    default_method_map, load_run_manifest, load_validated_method_scores, method_allows_unsigned,
    output_root, prepare_report, require_mapped_seeds, study_writer, update_run_manifest,
)
from community_notes_early_graph_triage.study.artifacts import (
    FACTOR_COMPANIONS, FitSource, factor_source, read_result,
)
from community_notes_early_graph_triage.study.signatures import graph_signature

BASELINE_METHODS = ("newest", "count", "mean")
SCORE_SEEDS = range(5)


def read_assembly_input(path, *companions, graph, reader, source=None, allow_unsigned=False):
    def checked_reader(report):
        if "graph_signature" not in report and not allow_unsigned:
            raise SystemExit(f"{path} has no graph signature. Rebuild its scores or use --allow-unsigned for historical reports.")
        if not allow_unsigned and report.get("artifact_sha256") is None:
            raise SystemExit(
                f"{path} is missing artifact digests; unsigned new bundles are not accepted"
            )
        return reader(report)

    # Always allow a missing graph_signature through the lock reader so checked_reader
    # can raise the signed-rebuild error; stale mismatched signatures still fail above.
    return read_result(
        path, *companions, graph=graph, reader=checked_reader, source=source, allow_unsigned=True,
    )


def publish_assembly(path, report, graphs, allow_unsigned):
    if any(graph_signature(directory) != signature for directory, signature in graphs.items()):
        raise RuntimeError("a cutoff bundle changed during assembly; rerun the report")
    if allow_unsigned:
        report["allow_unsigned_inputs"] = True
    write_json(path, report)


def _neural_family(name: str) -> bool:
    return name in {"G", "H", "C", "R"} or name.startswith(("G_mlp", "H_mlp", "C_mlp", "G_mean"))


def _completed_scores(
    root: Path, name: str, window: str, cutoff: int, note_ids: pd.Series, *,
    graph: str | None = None, allow_unsigned: bool = False, directory: Path | None = None,
) -> dict[int | None, np.ndarray]:
    """Read each validated score vector under the publisher's shared lock."""
    directory = Path(directory) if directory is not None else root / name
    graph = graph or graph_signature(graph_dir(window, cutoff))
    october = (window, cutoff) == ("2026-10-01", 12)
    baseline = name in BASELINE_METHODS
    july_graph = graph_signature(graph_dir("2026-07-01", cutoff)) if october and not baseline else None
    method_unsigned = allow_unsigned and method_allows_unsigned(name, directory)
    present = {}
    for seed in (None,) if baseline else SCORE_SEEDS:
        report = directory / ("metrics.json" if baseline else f"seed_{seed}.json")
        score_path = directory / "scores.parquet" if baseline else report.with_suffix(".parquet")
        companions = ()
        neural = _neural_family(name)
        if neural:
            companions = (report.with_suffix(".pt"),)
        elif name in FACTOR_COMPANIONS and not october:
            companions = (report.with_name(report.stem + FACTOR_COMPANIONS[name]),)
        source = None
        if october and (neural or name in FACTOR_COMPANIONS):
            july_root = _out("2026-07-01", cutoff)
            if neural:
                july = july_root / name / report.name
                source = FitSource(july, july.with_suffix(".pt"), july_graph)
            else:
                source = factor_source(july_root, name, seed, july_graph)
        elif not october and name in ("qsmf", "rank2_spread"):
            source = factor_source(root, "rank1" if name == "qsmf" else "rank2", seed, graph)
        scores = read_assembly_input(
            report, score_path, *companions, graph=graph, source=source,
            allow_unsigned=method_unsigned,
            reader=lambda _: _aligned(score_path, note_ids),
        )
        if scores is not None:
            present[seed] = scores
    return present


def _graph_keys(data_dir: Path, holdout: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    blob = load_graph(data_dir)
    data = blob["graph"]
    note_ids = [str(note_id) for note_id in blob["note_ids"]]
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    rows = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    _u, n, values = rating_edges(data)
    contrib = np.where(values == 1.0, 2.0, np.where(values == 0.5, 1.0, 0.0))
    twice = np.bincount(n, weights=contrib, minlength=int(data["note"].num_nodes)).astype(np.int64)
    count = data["note"].x[:, 0].cpu().numpy()
    keys = np.array([f"{int(round(count[i]))}:{int(twice[i])}" for i in rows])
    y_positive, _y_labeled, _hours = outcome_targets(holdout)
    return keys, y_positive


def _four(keys: np.ndarray, y: np.ndarray, scores: np.ndarray, groups: list[str]) -> dict:
    rows = []
    for key in groups:
        mask = keys == key
        rows.append(method_group_stats(y[mask], scores[mask]))
    return {
        "n_groups": len(rows),
        "size_weighted_recall": size_weighted(rows, "recall"),
        "size_weighted_precision": size_weighted(rows, "precision"),
        "pooled_recall": pooled(rows, "expected_positives", "positives"),
        "pooled_precision": pooled(rows, "expected_positives", "k"),
    }


def _matched_report(
    window: str,
    cutoff: int,
    methods: tuple[str, ...],
    *,
    out: Path,
    method_dirs: dict[str, Path] | None = None,
    allow_unsigned: bool = False,
) -> dict:
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    check_inputs = (
        prepare_report(method_dirs, methods, data_dir, graph, report_keys=("matched_summary",))
        if method_dirs else None
    )
    keys, y = _graph_keys(data_dir, holdout)
    groups = kept_groups(keys, y)
    out.mkdir(parents=True, exist_ok=True)
    if not groups:
        report = {
            "n_groups": 0,
            "status": "not run",
            "blocker": "no eligible matched groups",
            "random_tie": {
                "size_weighted_recall": None, "size_weighted_precision": None,
                "pooled_recall": None, "pooled_precision": None,
            },
            "methods": {name: {"status": "not run"} for name in methods},
        }
        if check_inputs is not None:
            check_inputs()
        publish_assembly(out / "summary.json", report, {data_dir: graph}, allow_unsigned)
        return report
    random_rows = [tie_statistics(y[keys == key]) for key in groups]
    random_summary = {
        "size_weighted_recall": size_weighted(random_rows, "recall"),
        "size_weighted_precision": size_weighted(random_rows, "precision"),
        "pooled_recall": pooled(random_rows, "expected_positives", "positives"),
        "pooled_precision": pooled(random_rows, "expected_positives", "k"),
    }
    report = {"n_groups": len(groups), "random_tie": random_summary, "methods": {}, "method_dirs": {}}
    loaded = {}
    for name in methods:
        if method_dirs is None:
            loaded[name] = _completed_scores(
                out.parent, name, window, cutoff, holdout["note_id"],
                graph=graph, allow_unsigned=allow_unsigned,
            )
        else:
            directory = method_dirs[name]
            report["method_dirs"][name] = str(directory)
            loaded[name] = load_validated_method_scores(
                name, directory, holdout["note_id"], graph=graph, allow_unsigned=allow_unsigned,
            )
    for name in methods:
        present = loaded[name]
        n_expected = 1 if name in BASELINE_METHODS else len(SCORE_SEEDS)
        if not present:
            report["methods"][name] = {"status": "not run"}
            continue
        stats = [_four(keys, y, scores, groups) for scores in present.values()]
        fields = ("size_weighted_recall", "size_weighted_precision", "pooled_recall", "pooled_precision")
        summary = {"n_seeds": len(stats), "status": "done" if len(stats) == n_expected else "incomplete"}
        for field in fields:
            values = [item[field] for item in stats]
            summary[field] = {"values": values}
            if len(values) == n_expected and n_expected > 1:
                arr = np.asarray(values, dtype=float)
                summary[field].update({"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "min": float(arr.min()), "max": float(arr.max())})
            elif n_expected == 1:
                summary[field]["value"] = values[0]
        if name in ("count", "mean", "H", "H_mlp2") and summary["status"] == "done":
            summary["matches_random_tie"] = all(
                abs(summary[field]["values"][i] - random_summary[field]) < 1e-8
                for field in fields
                for i in range(len(summary[field]["values"]))
            )
        report["methods"][name] = summary
        print(f"matched {name} {summary['status']}", flush=True)
    if check_inputs is not None:
        check_inputs()
    publish_assembly(out / "summary.json", report, {data_dir: graph}, allow_unsigned)
    return report


def matched(window: str = "2026-07-01", cutoff: int = 12, *, allow_unsigned: bool = False) -> None:
    methods = ("count", "mean", "G", "H", "C", "R", "rank1", "rank2")
    _matched_report(
        window, cutoff, methods,
        out=_out(window, cutoff) / "matched",
        allow_unsigned=allow_unsigned,
    )


@study_writer
def matched_from_manifest(
    window: str = "2026-07-01",
    cutoff: int = 12,
    *,
    allow_unsigned: bool = True,
) -> dict:
    """Matched analysis using absolute archive/output paths from run_manifest.json."""

    methods = ("count", "mean", "G_mlp1", "G_mlp2", "rank1", "rank2", "H_mlp2", "C_mlp2", "G_mean_mlp2")
    manifest = load_run_manifest() or {}
    if manifest.get("verify_status") not in (None, "ok"):
        raise SystemExit("verify_status is not ok; refuse matched publication")
    method_map = manifest.get("method_map") or default_method_map(methods=methods, window=window, cutoff=cutoff)
    require_mapped_seeds(method_map, ("count", "mean", "rank1", "rank2"))
    require_mapped_seeds(
        method_map, ("G_mlp1", "G_mlp2", "H_mlp2", "C_mlp2", "G_mean_mlp2"), require_checkpoint=True,
    )
    out = output_root() / window / f"cutoff_{cutoff}" / "matched"
    report = _matched_report(
        window, cutoff, methods,
        out=out,
        method_dirs={name: Path(method_map[name]) for name in methods},
        allow_unsigned=allow_unsigned,
    )
    update_run_manifest({"method_map": method_map, "matched_summary": str(out / "summary.json")})
    return report


def dropped_counts(window: str = "2026-07-01", cutoff: int = 12, *, allow_unsigned: bool = False) -> None:
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    y = (holdout["outcome"].to_numpy() == DROPPED).astype(np.int8)
    n = len(holdout)
    out = {}
    completion = {}
    root = _out(window, cutoff)
    for name in ("newest", "count", "mean", "G", "H", "C", "R", "rank1", "rank2", "qsmf"):
        present = _completed_scores(root, name, window, cutoff, holdout["note_id"], graph=graph, allow_unsigned=allow_unsigned)
        expected = 1 if name in BASELINE_METHODS else len(SCORE_SEEDS)
        completion[name] = {
            "status": "done" if len(present) == expected else ("incomplete" if present else "not run"),
            "seeds": list(present),
            "n_expected": expected,
        }
        if not present:
            continue
        rows = []
        for scores in present.values():
            rows.append({f"{frac:.2f}": tie_capture(scores, y, max(1, int(round(frac * n))))["positives_expected"] for frac in (0.01, 0.05, 0.10)})
        out[name] = rows
    publish_assembly(root / "dropped.json", {
        "interpretation": "Expected notes in the top slice with a recorded Helpful status and a different snapshot status.",
        "methods": out,
        "completion": completion,
    }, {data_dir: graph}, allow_unsigned)


@study_writer
def dropped_from_manifest(
    window: str = "2026-07-01",
    cutoff: int = 12,
    *,
    allow_unsigned: bool = True,
) -> dict:
    """Dropped-note sensitivity using absolute archive/output paths from the manifest."""
    from community_notes_early_graph_triage.data.labels import POSITIVE
    from community_notes_early_graph_triage.metrics import _k_for

    methods = ("newest", "G_mlp1", "G_mlp2", "H_mlp2")
    manifest = load_run_manifest() or {}
    if manifest.get("verify_status") not in (None, "ok"):
        raise SystemExit("verify_status is not ok; refuse dropped-note publication")
    method_map = manifest.get("method_map") or default_method_map(methods=methods, window=window, cutoff=cutoff)
    require_mapped_seeds(method_map, methods)
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    y_drop = (holdout["outcome"].to_numpy() == DROPPED).astype(np.int8)
    y_pos = (holdout["outcome"].to_numpy() == POSITIVE).astype(np.int8)
    n = len(holdout)
    fractions = (0.01, 0.05, 0.10)
    report = {"methods": {}, "method_dirs": {}, "n_pool": n, "n_dropped": int(y_drop.sum()), "n_positive": int(y_pos.sum())}
    check_inputs = prepare_report(method_map, methods, data_dir, graph, report_keys=("dropped_summary",))
    loaded = {}
    for name in methods:
        directory = Path(method_map[name])
        report["method_dirs"][name] = str(directory)
        loaded[name] = load_validated_method_scores(
            name, directory, holdout["note_id"], graph=graph, allow_unsigned=allow_unsigned,
        )
    for name in methods:
        present = loaded[name]
        n_expected = 1 if name in BASELINE_METHODS else len(SCORE_SEEDS)
        seed_rows = []
        for scores in present.values():
            row = {}
            for frac in fractions:
                k = _k_for(n, frac)
                helpful = tie_capture(scores, y_pos, k)["positives_expected"]
                dropped = tie_capture(scores, y_drop, k)["positives_expected"]
                row[f"{frac:.2f}"] = {
                    "k": k,
                    "expected_helpful": float(helpful),
                    "expected_dropped": float(dropped),
                    "net_one_point_per_drop": float(helpful - dropped),
                }
            seed_rows.append(row)
        summary = {"n_seeds": len(seed_rows), "status": "done", "values": seed_rows}
        if n_expected > 1:
            for frac in fractions:
                key = f"{frac:.2f}"
                nets = [row[key]["net_one_point_per_drop"] for row in seed_rows]
                helps = [row[key]["expected_helpful"] for row in seed_rows]
                drops = [row[key]["expected_dropped"] for row in seed_rows]
                summary[key] = {
                    "expected_helpful_mean": float(np.mean(helps)),
                    "expected_dropped_mean": float(np.mean(drops)),
                    "net_one_point_per_drop_mean": float(np.mean(nets)),
                    "net_one_point_per_drop_values": nets,
                }
        else:
            summary["0.01"] = seed_rows[0]["0.01"]
            summary["0.05"] = seed_rows[0]["0.05"]
            summary["0.10"] = seed_rows[0]["0.10"]
        report["methods"][name] = summary
        print(f"dropped {name} done", flush=True)
    check_inputs()
    out = output_root() / window / f"cutoff_{cutoff}" / "dropped.json"
    publish_assembly(out, report, {data_dir: graph}, allow_unsigned)
    update_run_manifest({"method_map": method_map, "dropped_summary": str(out)})
    return report


def replay(window: str = "2026-07-01", cutoff: int = 12, *, allow_unsigned: bool = False) -> None:
    """Descriptive reordering of ratings that were observed inside 48 hours.

    This does not show that a policy would have caused an earlier resolution.
    The raters chose which notes to rate.
    """
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    snapshot = snapshot_dir()
    status_path = snapshot / "noteStatusHistory-00000.zip"
    ratings_path = snapshot / "ratings_pre_cutoff_48h.parquet"
    verify_cutoff_sources(data_dir, status_sha256=status_path, ratings_sha256=ratings_path)
    status = load_status(status_path)
    status["note_id"] = status["noteId"].astype(str)
    status = status.loc[status["note_id"].isin(set(holdout["note_id"]))]
    first = status.set_index("note_id")["timestampMillisOfFirstNonNMRStatus"]
    created = holdout["created_ms"].to_numpy(dtype=np.int64)
    first_ts = holdout["note_id"].map(first).to_numpy(dtype=np.float64)
    horizon = created + 48 * HOUR_MS
    cutoff_ms = created + cutoff * HOUR_MS
    ratings = pd.read_parquet(
        ratings_path,
        columns=["note_id", "rating_ms"],
    )
    ratings["note_id"] = ratings["note_id"].astype(str)
    ratings = ratings.loc[ratings["note_id"].isin(set(holdout["note_id"]))].copy()
    from community_notes_early_graph_triage.data.graph import rating_millis

    ratings["rating_ms"] = rating_millis(ratings["rating_ms"])
    position = {note_id: i for i, note_id in enumerate(holdout["note_id"])}
    ratings["row"] = ratings["note_id"].map(position)
    row = ratings["row"].to_numpy(dtype=np.int64)
    when = ratings["rating_ms"].to_numpy(dtype=np.int64)
    after = when > cutoff_ms[row]
    before_horizon = when <= horizon[row]
    has_exit = np.isfinite(first_ts[row])
    before_exit = np.where(has_exit, when < first_ts[row], True)
    keep = after & before_horizon & before_exit
    eligible = pd.DataFrame({"row": row[keep], "when": when[keep]}).sort_values(["row", "when"])
    counts = np.bincount(eligible["row"].to_numpy(), minlength=len(holdout)).astype(np.int64)
    n_post = int(counts.sum())
    y_positive, _labeled, hours = outcome_targets(holdout)
    success = (y_positive == 1) & np.isfinite(hours) & (hours <= 48) & (counts > 0)
    root = _out(window, cutoff)
    methods = ["newest", "count", "mean", "rank1", "rank2", "G", "R"]
    report = {
        "interpretation": (
            "Replay spends observed post-cutoff ratings in score order. "
            "It does not show that a different queue would have made raters act sooner."
        ),
        "n_post": n_post,
        "n_snapshot_positives": int(y_positive.sum()),
        "methods": {},
    }
    keys = draw_tie_keys(holdout["note_id"].to_numpy())
    for name in methods:
        present = _completed_scores(root, name, window, cutoff, holdout["note_id"], graph=graph, allow_unsigned=allow_unsigned)
        n_expected = 1 if name in BASELINE_METHODS else len(SCORE_SEEDS)
        if len(present) != n_expected:
            report["methods"][name] = {"status": "incomplete" if present else "not run"}
            continue
        seed_rows = []
        for scores in present.values():
            fractions = {}
            for frac in (0.01, 0.05, 0.10):
                budget = int(round(frac * n_post))
                counted = []
                medians = []
                for draw in range(keys.shape[0]):
                    order = np.lexsort((keys[draw], -scores))
                    remaining = budget
                    got = []
                    for note in order:
                        need = int(counts[note])
                        if need == 0 or remaining <= 0:
                            continue
                        if remaining < need:
                            break
                        remaining -= need
                        if success[note]:
                            got.append(note)
                    counted.append(len(got))
                    finite = [hours[note] for note in got if np.isfinite(hours[note])]
                    if finite:
                        medians.append(float(np.median(finite)))
                mean_count = float(np.mean(counted)) if counted else 0.0
                fractions[f"{frac:.2f}"] = {
                    "budget": budget,
                    "mean_notes_that_count": mean_count,
                    "fraction_of_snapshot_positives": mean_count / int(y_positive.sum()) if y_positive.sum() else None,
                    "n_paths_defined": len(medians),
                    "mean_of_path_medians_hours": float(np.mean(medians)) if medians else None,
                }
            seed_rows.append(fractions)
        report["methods"][name] = {"status": "done", "seeds": seed_rows}
        print(f"replay {name}", flush=True)
    publish_assembly(root / "replay.json", report, {data_dir: graph}, allow_unsigned)


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "matched"
    args = sys.argv[2:]
    options = {}
    if "--allow-unsigned" in args:
        args.remove("--allow-unsigned")
        options["allow_unsigned"] = True
    if args and command != "camps":
        raise SystemExit(f"usage: assemble {command} [--allow-unsigned]")
    if command == "matched":
        matched(**options)
    elif command == "matched-mapped":
        matched_from_manifest(**({} if not options else {"allow_unsigned": True}))
    elif command == "dropped":
        dropped_counts(**options)
    elif command == "dropped-mapped":
        dropped_from_manifest(**({} if not options else {"allow_unsigned": True}))
    elif command == "replay":
        replay(**options)
    elif command == "camps":
        from community_notes_early_graph_triage.report.camps import camps

        if not args:
            camps(**options)
        elif args == ["all"]:
            camps(window="2026-01-01", dev_start="2026-02-01", dev_end="2026-03-01", **options)
            camps(window="2026-04-01", dev_start="2026-05-01", dev_end="2026-06-01", **options)
            camps(**options)
            camps(window="2026-10-01", dev_start=None, dev_end=None, factor_window="2026-07-01", **options)
        else:
            raise SystemExit("usage: assemble camps [all]")
    else:
        raise SystemExit(f"unknown command {command}")


if __name__ == "__main__":
    main()
