"""Figures for the private draft. A stochastic range is five runs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from community_notes_early_graph_triage import config
from community_notes_early_graph_triage.paths import graph_dir, ms, result_dir

SNAPSHOT = "5 December 2026 snapshot"
EDGE = "observation edge 2026-12-03T04:46:59.975Z"


def _output_dir() -> Path:
    root = config.CODE_ROOT
    final = root.parent / "final"
    if root.name == "code" and root.parent.name == "project" and final.is_dir():
        return final / "figures"
    return root / "figures"


def _report_results_root() -> Path:
    live = config.results_root()
    bundled = config.CODE_ROOT / "report" / "results"
    # Keep one source for all plots; never fill holes in a live run with old results.
    if not os.environ.get("RESULTS_ROOT") and not live.exists() and bundled.is_dir():
        return bundled
    return live


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _recall(summary: dict | None) -> tuple[float, float, float] | None:
    if not summary or summary.get("status") == "not run" or "mean" not in summary:
        return None
    return float(summary["mean"]), float(summary["min"]), float(summary["max"])


def pipeline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.set_axis_off()
    steps = ["July fit", "August loss", "Freeze 780", "July–August refit", "September queue"]
    for i, label in enumerate(steps):
        ax.add_patch(plt.Rectangle((i * 1.6, 0), 1.4, 0.8, fill=False))
        ax.text(i * 1.6 + 0.7, 0.4, label, ha="center", va="center", fontsize=8)
        if i:
            ax.annotate("", xy=(i * 1.6, 0.4), xytext=(i * 1.6 - 0.2, 0.4), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.2, 8.2)
    ax.set_ylim(-0.2, 1.1)
    fig.suptitle(f"Selection then refit. {SNAPSHOT}. {EDGE}.")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def cutoff_curves(path: Path) -> None:
    root = _report_results_root()
    hours = [6, 12, 24, 48]
    series = {"G": [], "H": [], "count": [], "mean": []}
    for hour in hours:
        base = root / "2026-07-01" / f"cutoff_{hour}"
        for name in series:
            if name in ("count", "mean"):
                metrics = _read(base / name / "metrics.json")
                value = None if metrics is None else metrics["at_frac"]["0.01"]["recall"]
                series[name].append(value)
            else:
                summary = _read(base / name / "summary.json")
                got = _recall(summary)
                series[name].append(None if got is None else got[0])
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, values in series.items():
        ax.plot(hours, [np.nan if v is None else v for v in values], marker="o", label=name)
    ax.set_xlabel("Cutoff (hours)")
    ax.set_ylabel("Recall@1% of snapshot Helpful")
    ax.set_title(f"September queue by cutoff. Five-run mean where a model was refit.\n{SNAPSHOT}. {EDGE}.")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def month_bars(path: Path) -> None:
    root = _report_results_root()
    labels = ["March", "June", "September", "October"]
    windows = [
        root / "2026-01-01" / "cutoff_12" / "G" / "summary.json",
        root / "2026-04-01" / "cutoff_12" / "G" / "summary.json",
        root / "2026-07-01" / "cutoff_12" / "G" / "summary.json",
        root / "2026-10-01" / "cutoff_12" / "G" / "summary.json",
    ]
    means, lows, highs = [], [], []
    for item in windows:
        got = _recall(_read(item))
        if got is None:
            means.append(np.nan)
            lows.append(0)
            highs.append(0)
        else:
            means.append(got[0])
            lows.append(got[0] - got[1])
            highs.append(got[2] - got[0])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, means, yerr=[lows, highs], capsize=4)
    ax.set_ylabel("Recall@1%")
    ax.set_title(f"Typed encoder across holdout months. Error bars are the five-run min and max.\n{SNAPSHOT}. {EDGE}.")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def pqr_sketch(path: Path) -> None:
    """Five-rater schematic. Notes P, Q, and R are not a fitted sample."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    points = {"r1": (1.15, 0.35), "r2": (0.85, 1.05), "r3": (-1.15, 0.55), "r4": (-0.75, -1.05), "r5": (0.18, 0.08)}
    colors = {"r1": "#1b4f72", "r2": "#1b4f72", "r3": "#922b21", "r4": "#922b21", "r5": "#888888"}
    for name, (x, y) in points.items():
        ax.scatter([x], [y], s=90, c=colors[name], zorder=3)
        ax.text(x + 0.06, y + 0.06, name, fontsize=9)
    ax.annotate("P", (1.05, 0.72), fontsize=13, fontweight="bold")
    ax.annotate("Q", (-0.15, 0.95), fontsize=13, fontweight="bold")
    ax.annotate("R", (0.32, -0.22), fontsize=13, fontweight="bold")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.6, 1.7)
    ax.set_xlabel("Aligned column 1 (leading uncentered axis)")
    ax.set_ylabel("Aligned column 2")
    ax.set_title(
        "Schematic of five raters. P is one camp, Q is mixed, R is unassigned.\n"
        f"Not a fitted sample. A stochastic range elsewhere is five runs.\n{SNAPSHOT}. {EDGE}."
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def camp_chart(path: Path) -> None:
    summary = _read(_report_results_root() / "2026-07-01" / "cutoff_12" / "camps" / "summary.json")
    if summary is None:
        print("camp chart skipped")
        return
    labels, means, lows, highs = [], [], [], []
    for name, block in summary.get("methods", {}).items():
        if block.get("status") != "done":
            continue
        mixed = block["by_camp"]["mixed"]
        diagonal = mixed.get("diagonal")
        if diagonal and diagonal.get("status") == "done":
            labels.append(name)
            means.append(diagonal["mean"] if "mean" in diagonal else diagonal["values"][0])
            lows.append(means[-1] - diagonal["min"])
            highs.append(diagonal["max"] - means[-1])
            continue
        ranges = mixed.get("range_across_partitions_at_fixed_seed") or []
        if ranges and ranges[0].get("status") == "done":
            row = ranges[0]
            labels.append(name)
            center = row.get("mean", row["values"][0])
            means.append(center)
            lows.append(center - row["min"])
            highs.append(row["max"] - center)
    if not labels:
        print("camp chart skipped")
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, means, yerr=[lows, highs], capsize=3)
    ax.set_ylabel("Recall@1% inside the mixed camp")
    ax.set_title(
        "September queue, mixed camp. Diagonal for a five-seed method.\n"
        f"Deterministic bars span partitions. Five-run min and max. {SNAPSHOT}. {EDGE}."
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def budget_plot(path: Path) -> None:
    report = _read(_report_results_root() / "2026-07-01" / "cutoff_12" / "replay.json")
    if report is None:
        print("budget plot skipped")
        return
    fractions = ("0.01", "0.05", "0.10")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, block in report.get("methods", {}).items():
        if block.get("status") != "done":
            continue
        seeds = block["seeds"]
        means, lows, highs = [], [], []
        for frac in fractions:
            values = [seed[frac]["fraction_of_snapshot_positives"] for seed in seeds]
            arr = np.asarray(values, dtype=float)
            means.append(float(arr.mean()))
            lows.append(float(arr.mean() - arr.min()))
            highs.append(float(arr.max() - arr.mean()))
        ax.errorbar([1, 5, 10], means, yerr=[lows, highs], marker="o", capsize=3, label=name)
    ax.set_xlabel("Budget, percent of eligible post-cutoff ratings")
    ax.set_ylabel("Share of snapshot-Helpful notes\nwith eligible piles fully paid")
    ax.set_title(
        "Observed replay: only first exits to Helpful by hour 48 count.\n"
        "Ranges span five stochastic runs.\n"
        f"{SNAPSHOT}; {EDGE}.",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def signed_raters(json_path: Path, png_path: Path) -> None:
    """Sampled signed rater graph. The figure is not a model input."""
    data_dir = graph_dir("2026-07-01", 12)
    graph_path = data_dir / "hetero_graph.pt"
    rater_map_path = data_dir / "rater_id_map.parquet"
    fit_path = result_dir("2026-07-01", 12) / "rank2" / "seed_0_factors.npz"
    missing = [path for path in (graph_path, rater_map_path, fit_path) if not path.exists()]
    if missing:
        print(f"signed raters skipped; missing inputs: {', '.join(map(str, missing))}")
        return

    import networkx as nx
    import pandas as pd

    from community_notes_early_graph_triage.data.graph_files import load_graph, rating_edges
    from community_notes_early_graph_triage.models.factors import align_factors

    blob = load_graph(data_dir)
    created = blob["graph"]["note"].created_ms.cpu().numpy().astype(np.int64)
    u, n, values = rating_edges(blob["graph"])
    train = created[n] < ms("2026-09-01")
    keep = train & (values != 0.5)
    n_raters = int(blob["graph"]["rater"].num_nodes)
    counts = np.bincount(u[keep], minlength=n_raters)
    rater_ids = pd.read_parquet(rater_map_path)["rater_id"].astype(str).tolist()
    eligible = sorted(rater_ids[i] for i in np.flatnonzero(counts >= 5))
    chosen = np.random.default_rng(0).choice(np.array(eligible), size=200, replace=False)
    chosen = [str(rater_id) for rater_id in chosen]
    id_of = {i: rater_id for i, rater_id in enumerate(rater_ids)}
    index_of = {rater_id: i for i, rater_id in enumerate(rater_ids)}
    flag = np.zeros(n_raters, dtype=bool)
    flag[[index_of[rater_id] for rater_id in chosen]] = True
    books = {rater_id: {} for rater_id in chosen}
    for rater, note, value in zip(u[keep & flag[u]], n[keep & flag[u]], values[keep & flag[u]]):
        books[id_of[int(rater)]][int(note)] = 1 if value == 1.0 else -1
    nominations = {}
    pair_a = {}
    for source in chosen:
        ranked = []
        notes_u = books[source]
        for target in chosen:
            if target == source:
                continue
            common = notes_u.keys() & books[target].keys()
            if len(common) < 5:
                continue
            agree = sum(notes_u[note] == books[target][note] for note in common)
            a_uv = (agree - (len(common) - agree)) / len(common)
            if a_uv == 0:
                continue
            pair = tuple(sorted((source, target)))
            pair_a[pair] = a_uv
            ranked.append((-len(common), -abs(a_uv), target, a_uv, len(common)))
        ranked.sort()
        nominations[source] = [
            {"target": item[2], "n_common": item[4], "a_uv": item[3]} for item in ranked[:10]
        ]
    undirected = []
    seen = set()
    for source, rows in nominations.items():
        for row in rows:
            pair = tuple(sorted((source, row["target"])))
            if pair in seen:
                continue
            seen.add(pair)
            undirected.append({"min_id": pair[0], "max_id": pair[1], "a_uv": pair_a[pair]})
    undirected.sort(key=lambda item: (item["min_id"], item["max_id"]))
    with np.load(fit_path) as fit:
        f_u = fit["f_u"].copy()
        n_train = fit["n_train"].copy()
        rater_graph = fit["rater_graph"].copy()
    aligned = align_factors(f_u, n_train)
    compact = np.full(n_raters, -1, dtype=np.int64)
    compact[rater_graph] = np.arange(len(rater_graph))
    active = n_train >= 5
    threshold = float(np.median(np.abs(aligned[active, 0]))) if np.any(active) else np.inf
    node_sign = {}
    for rater_id in chosen:
        row = int(compact[index_of[rater_id]])
        if row < 0 or n_train[row] < 5 or abs(aligned[row, 0]) < threshold or aligned[row, 0] == 0:
            node_sign[rater_id] = "unassigned"
        elif aligned[row, 0] > 0:
            node_sign[rater_id] = "positive"
        else:
            node_sign[rater_id] = "negative"
    payload = {
        "generator_seed": 0,
        "layout_seed": 0,
        "population_order": "eligible rater ids sorted lexicographically before the draw",
        "rater_ids": chosen,
        "nominations": nominations,
        "edges": undirected,
        "node_sign": node_sign,
        "axis": "sign of aligned column 1 from rank-2 seed 0, the leading uncentered axis",
        "snapshot": SNAPSHOT,
        "observation_edge": EDGE,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload) + "\n")
    graph = nx.Graph()
    graph.add_nodes_from(chosen)
    graph.add_edges_from((item["min_id"], item["max_id"], {"a": item["a_uv"]}) for item in undirected)
    layout = nx.spring_layout(graph, seed=0)
    fig, ax = plt.subplots(figsize=(8, 8))
    sign_color = {"positive": "#1b4f72", "negative": "#922b21", "unassigned": "#b0b0b0"}
    nx.draw_networkx_nodes(
        graph, layout, ax=ax, node_size=28,
        node_color=[sign_color[node_sign[node]] for node in graph.nodes],
    )
    positive_edges = [(a, b) for a, b, data in graph.edges(data=True) if data["a"] > 0]
    negative_edges = [(a, b) for a, b, data in graph.edges(data=True) if data["a"] < 0]
    nx.draw_networkx_edges(graph, layout, edgelist=positive_edges, ax=ax, edge_color="#1b4f72", alpha=0.35, width=0.6)
    nx.draw_networkx_edges(graph, layout, edgelist=negative_edges, ax=ax, edge_color="#922b21", alpha=0.35, width=0.6)
    ax.set_axis_off()
    ax.set_title(
        "200 raters. An edge exists when either rater nominated the other.\n"
        f"Node color is the sign of aligned column 1, rank-2 seed 0. Layout seed 0.\n{SNAPSHOT}. {EDGE}."
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    print(f"signed raters {len(undirected)} edges", flush=True)


def main() -> None:
    out = _output_dir()
    out.mkdir(parents=True, exist_ok=True)
    pipeline(out / "pipeline.png")
    pqr_sketch(out / "pqr.png")
    cutoff_curves(out / "cutoffs.png")
    month_bars(out / "months.png")
    camp_chart(out / "camps.png")
    budget_plot(out / "budget.png")
    signed_raters(out / "signed_raters.json", out / "signed_raters.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
