"""Compare two frozen 12-hour training windows and a prior for unseen raters."""

import argparse
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
import torch

from community_notes_early_graph_triage.config import CODE_ROOT, DECEMBER_SNAPSHOT, HOUR_MS, RELATIONS
from community_notes_early_graph_triage.data.cutoffs import pool_at_cutoff, ratings_at_cutoff
from community_notes_early_graph_triage.data.graph import build_graph
from community_notes_early_graph_triage.data.graph_files import load_graph, load_pool
from community_notes_early_graph_triage.data.identity import file_digest, identity
from community_notes_early_graph_triage.data.labels import CRH, NEGATIVE, POSITIVE, inconsistent_status_mask, load_status
from community_notes_early_graph_triage.metrics import _k_for, tie_capture, write_json
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import graph_dir, ms, snapshot_dir
from community_notes_early_graph_triage.study.archive_map import SEEDS
from community_notes_early_graph_triage.study.fit import _bce
from community_notes_early_graph_triage.study.signatures import graph_signature

from cutoff_transfer import ANCHOR, read_ratings
from september_followups import check_output


DATES = {
    "july_september": "2026-07-01",
    "march_september": "2026-03-01",
}
END = "2026-10-01"
MONTHS = {"october": (END, "2026-11-01"), "november": ("2026-11-01", "2026-12-01")}
SOURCE_WINDOWS = ("2026-01-01", "2026-04-01", "2026-07-01")
STEPS = {"G2": 480, "H2": 7600}
RARE_MAX = 5
FIXED_HORIZON = 72


def read_training():
    """Merge the three archived hour-12 graphs into a shared training index.

    Each edge's note index is a row in the returned table of labeled notes.
    The vocabulary gives each rater the same embedding row in both fits.
    Each window's degree series counts votes on *all* notes in that window,
    including notes whose status does not enter the training loss. The source
    graph signatures identify the inputs used for the saved checkpoints.
    """
    notes, edges = [], []
    degree_parts = {name: [] for name in DATES}
    sources = {}
    offset = 0
    for source in SOURCE_WINDOWS:
        directory = graph_dir(source, ANCHOR)
        sources[source] = graph_signature(directory)
        blob = load_graph(directory)
        graph = blob["graph"]
        rater_ids = np.asarray(blob["rater_ids"], dtype=object)
        dates = graph["note"].created_ms.numpy()
        pool = load_pool(directory)
        qualifying = pool["created_ms"].between(ms(DATES["march_september"]), ms(END), inclusive="left")
        labeled = pool.loc[qualifying & pool["outcome"].isin((POSITIVE, NEGATIVE))]
        rows = pd.Index(blob["note_ids"], dtype=str).get_indexer(labeled["note_id"])
        if (rows < 0).any():
            raise ValueError(f"training labels do not align with {source}")
        lookup = np.full(len(dates), -1, dtype=np.int64)
        lookup[rows] = offset + np.arange(len(rows))
        x = graph["note"].x.numpy()[rows]
        notes.append(labeled.assign(count=x[:, 0], vote_mean=x[:, 1]))
        offset += len(rows)
        period = {name: (dates >= ms(start)) & (dates < ms(END)) for name, start in DATES.items()}
        degrees = {name: np.zeros(len(rater_ids), dtype=np.int64) for name in DATES}
        for relation, key in enumerate(RELATIONS):
            rater, note = graph["rater", key, "note"].edge_index.numpy()
            for name, keep_notes in period.items():
                degrees[name] += np.bincount(rater[keep_notes[note]], minlength=len(rater_ids))
            positions = lookup[note]
            supervised = positions >= 0
            edges.append(pd.DataFrame({"rater_id": rater_ids[rater[supervised]], "note": positions[supervised], "relation": relation}))
        for name, counts in degrees.items():
            keep = counts > 0
            degree_parts[name].append(pd.Series(counts[keep], index=rater_ids[keep]))
        print(f"Loaded {source} training graph", flush=True)
    notes = pd.concat(notes, ignore_index=True)
    if not notes["note_id"].is_unique:
        raise ValueError("training source windows overlap")
    edges = pd.concat(edges, ignore_index=True)
    vocabulary = pd.Index(sorted(edges["rater_id"].unique()), dtype=str)
    degrees = {name: pd.concat(parts).groupby(level=0, sort=False).sum() for name, parts in degree_parts.items()}
    return notes, edges, vocabulary, degrees, sources


def operators(rater, note, relation, counts, fit, supported):
    """Build one note-by-rater matrix for each rating type in RELATIONS order.

    A supported rater contributes 1 / sqrt(rater fit degree × note count).
    The note count includes every early vote, even from raters whose messages
    are omitted. Multiplying by the embedding table sums messages per note.
    """
    matrices = []
    for key in range(len(RELATIONS)):
        keep = (relation == key) & supported[rater]
        source, destination = rater[keep], note[keep]
        weights = (1 / np.sqrt(fit[source] * counts[destination])).astype(np.float32)
        matrix = coo_matrix((weights, (destination, source)), shape=(len(counts), len(fit))).tocsr()
        matrices.append(torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices), torch.from_numpy(matrix.data),
            size=matrix.shape, check_invariants=True,
        ))
    return matrices


def features_and_operators(notes, edges, vocabulary, degrees, start):
    """Build the supervised inputs for notes created in [start, END).

    Features (early rating count, mean helpfulness), binary labels, and matrix
    rows follow the selected notes in their original order. Matrix columns and
    the two returned rater arrays follow the shared vocabulary. The first
    array gives each rater's fit degree across the window. The second marks
    raters with at least one vote on a selected labeled note. Only those
    raters supply learned messages.
    """
    selected = notes["created_ms"].between(ms(start), ms(END), inclusive="left").to_numpy()
    offset = np.full(len(notes), -1, dtype=np.int64)
    offset[selected] = np.arange(selected.sum())
    position = offset[edges["note"].to_numpy()]
    keep = position >= 0
    raters = vocabulary.get_indexer(edges.loc[keep, "rater_id"])
    assert np.all(raters >= 0)
    fit = degrees.reindex(vocabulary, fill_value=0).to_numpy(dtype=np.int64)
    supported = np.bincount(raters, minlength=len(fit)) > 0
    features = notes.loc[selected, ["count", "vote_mean"]].to_numpy(dtype=np.float32)
    labels = notes.loc[selected, "outcome"].eq(POSITIVE).to_numpy(dtype=np.float32)
    counts = features[:, 0].astype(np.int64)
    np.testing.assert_array_equal(np.bincount(position[keep], minlength=len(counts)), counts)
    assert np.all(fit[supported] > 0)
    matrices = operators(raters, position[keep], edges.loc[keep, "relation"].to_numpy(), counts, fit, supported)
    return torch.from_numpy(features), torch.from_numpy(labels), matrices, fit, supported


def graph_score(model, features, matrices, prior=None):
    """Return one sigmoid score per note, in feature-row order.

    Each relation matrix sums normalized rater embeddings for the same notes.
    Alpha weights those sums by vote type. The optional prior is an already
    weighted contribution for unseen raters, shaped (notes, embedding width).
    Beta scales the combined graph vector before the MLP reads it alongside
    the note's early count and mean helpfulness.
    """
    latent = sum(model.alpha[i] * torch.sparse.mm(op, model.rater.weight) for i, op in enumerate(matrices))
    if prior is not None:
        latent = latent + prior
    logits = model.mlp(torch.cat((model.beta * latent, features), dim=1)).squeeze(-1)
    return logits.sigmoid()


def check_sparse_fit():
    """Compare forward scores and all parameter gradients with the PyG layer."""
    notes = pd.DataFrame({"note_id": ["a", "b", "c", "d"], "created_ms": [0] * 4, "cutoff_ms": [3] * 4})
    rows = pd.DataFrame({
        "note_id": ["a", "a", "a", "b", "c"], "rater_id": ["u", "v", "w", "u", "w"], "rating_ms": [1] * 5,
        "helpfulness": ["HELPFUL", "NOT_HELPFUL", "SOMEWHAT_HELPFUL", "NOT_HELPFUL", "HELPFUL"],
    })
    graph, _, _ = build_graph(rows, notes)
    fit, loss = np.array([30, 2, 8]), np.array([3, 1, 0])
    count = graph["note"].x[:, 0]
    graph["note"].degree = count
    graph["rater"].fit_degree = torch.from_numpy(fit.astype(np.float32))
    graph["rater"].loss_degree = torch.from_numpy(loss.astype(np.float32))
    edges = [graph["rater", key, "note"].edge_index.numpy() for key in RELATIONS]
    r, n = np.concatenate(edges, axis=1)
    kinds = np.repeat(np.arange(3), [edge.shape[1] for edge in edges])
    ops = operators(r, n, kinds, count.numpy().astype(int), fit, loss > 0)
    torch.manual_seed(310)
    original = TypedEncoder(3, mlp_depth=2)
    fast = TypedEncoder(3, mlp_depth=2)
    fast.load_state_dict(original.state_dict())
    a, b = original(graph), graph_score(fast, graph["note"].x, ops)
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    a.square().sum().backward()
    b.square().sum().backward()
    for p, q in zip(original.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)


def fit_or_load(path, method, seed, features, labels, matrices, n_raters):
    # The two windows share the exact same rater universe, row order and initialization.
    torch.manual_seed(seed)
    model = TypedEncoder(n_raters, mlp_depth=2) if method == "G2" else CountMeanHead(mlp_depth=2)
    if path.is_file():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["loss"]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(STEPS[method]):
        optimizer.zero_grad()
        probabilities = (graph_score(model, features, matrices) if method == "G2"
                         else model.mlp(features).squeeze(-1).sigmoid())
        loss = _bce(probabilities, labels)
        loss.backward()
        optimizer.step()
    final_loss = loss.detach().item()
    if not np.isfinite(final_loss):
        raise ValueError(f"{method} seed {seed} produced a non-finite loss")
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        staged = Path(handle.name)
    try:
        torch.save({"state_dict": model.state_dict(), "loss": final_loss}, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return model.eval(), final_loss


def test_inputs(month, ratings_path):
    """Assemble the frozen-fit evaluation queue in pool-row order.

    Each retained rating carries a rater ID, a destination row in the pool,
    and a vote type. Count and mean use all retained ratings. The final two
    arrays mark notes whose first recorded exit was Helpful by hour 72 and
    notes old enough for the full 72 hours to be observable, respectively.
    The snapshot-Helpful outcome is available separately in the pool.
    """
    start, end = MONTHS[month]
    status = load_status(snapshot_dir() / "noteStatusHistory-00000.zip")
    observation_edge = status["createdAtMillis"].max()
    status = status.loc[status["createdAtMillis"].between(ms(start), ms(end), inclusive="left") & ~inconsistent_status_mask(status)]
    pool = pool_at_cutoff(status, ANCHOR, start)
    notes = pool[["note_id", "created_ms"]]
    ratings = ratings_at_cutoff(read_ratings(ratings_path, notes["note_id"]), notes, ANCHOR)
    if not len(ratings):
        raise ValueError(f"rating archive contains no pre-cutoff {month} votes")
    note = pd.Index(notes["note_id"]).get_indexer(ratings["note_id"])
    relation = ratings["helpfulness"].map({"HELPFUL": 0, "SOMEWHAT_HELPFUL": 1, "NOT_HELPFUL": 2}).to_numpy()
    assert (note >= 0).all() and np.isfinite(relation).all()
    count = np.bincount(note, minlength=len(pool))
    total = np.bincount(note, weights=1 - relation * 0.5, minlength=len(pool))
    means = np.divide(total, count, out=np.zeros(len(pool)), where=count > 0)
    x = torch.from_numpy(np.column_stack((count, means)).astype(np.float32))
    aligned = status.set_index("noteId").loc[pool["note_id"]]
    horizon = pool["created_ms"].to_numpy() + FIXED_HORIZON * HOUR_MS
    first = aligned["timestampMillisOfFirstNonNMRStatus"].to_numpy()
    first_helpful = aligned["firstNonNMRStatus"].eq(CRH).to_numpy() & (first <= horizon)
    return pool, x, ratings["rater_id"], note, relation, count, first_helpful, horizon <= observation_edge


def metrics(y, keep, scores):
    """Rank only the kept notes, allocating 1% of that group's size as slots.

    Each method supplies one score vector per run. Boundary ties receive
    fractional credit. Recall divides mean captures by positives in the
    group, and the G2–H2 differences pair runs with the same seed.
    """
    n = int(keep.sum())
    positive = int(y[keep].sum())
    if not n or not positive:
        return {"notes": n, "positives": positive, "slots": _k_for(n, 0.01) if n else 0}
    k = _k_for(n, 0.01)
    methods = {}
    for name, values in scores.items():
        counts = [tie_capture(score[keep], y[keep], k)["positives_expected"] for score in values]
        methods[name] = {"captures": counts, "mean_captures": mean(counts), "min_captures": min(counts),
                         "sample_sd": stdev(counts) if len(counts) > 1 else None, "mean_recall": mean(counts) / positive}
    difference = np.array(methods["G2"]["captures"]) - methods["H2"]["captures"]
    return {"notes": n, "positives": positive, "slots": k, "methods": methods,
            "G2_minus_H2": {"by_seed": difference.tolist(), "mean": float(difference.mean()),
                            "sample_sd": float(difference.std(ddof=1)), "G2_wins": int((difference > 0).sum())}}


def run(month, ratings_path, cache):
    check_sparse_fit()
    notes, train_edges, vocabulary, degrees, sources = read_training()
    key = identity({"sources": sources, "steps": STEPS, "windows": DATES, "end": END,
                    "torch": str(torch.__version__), "threads": torch.get_num_threads(), "script": file_digest(Path(__file__))})
    cache = cache / key
    cache.mkdir(parents=True, exist_ok=True)
    p, x, raters, note, relation, count, first_helpful, observable = test_inputs(month, ratings_path)
    y = p["outcome"].eq(POSITIVE).to_numpy()
    all_notes = np.ones(len(p), dtype=bool)
    mapped = vocabulary.get_indexer(raters)
    # The final row is used only for ratings outside the shared embedding table.
    mapped[mapped < 0] = len(vocabulary)
    results, support, score_sets = {}, {}, {}
    for window, start in DATES.items():
        fx, labels, matrices, fit, trained = features_and_operators(notes, train_edges, vocabulary, degrees[window], start)
        fit, trained = np.append(fit, 0), np.append(trained, False)
        known_rating = degrees[window].reindex(raters, fill_value=0).to_numpy() > 0
        has_trained = np.bincount(note[trained[mapped]], minlength=len(p)) > 0
        has_unseen = np.bincount(note[~known_rating], minlength=len(p)) > 0
        has_seen = np.bincount(note[known_rating], minlength=len(p)) > 0
        test_matrices = operators(mapped, note, relation, count, fit, trained)
        rare = trained & (fit <= RARE_MAX)
        unseen_counts = np.column_stack([
            np.bincount(note[(relation == i) & ~known_rating], minlength=len(p)) for i in range(len(RELATIONS))
        ])
        safe_degree = torch.from_numpy(np.sqrt(np.maximum(count, 1)).astype(np.float32))
        unseen_counts = torch.from_numpy(unseen_counts.astype(np.float32)) / safe_degree[:, None]
        scores = {method: [] for method in ("G2", "H2", "G2_rare_prior")}
        losses = {method: [] for method in ("G2", "H2")}
        for seed in SEEDS:
            for method in ("G2", "H2"):
                started = time.monotonic()
                path = cache / f"{window}_{method}_{seed}.pt"
                model, loss = fit_or_load(path, method, seed, fx, labels, matrices, len(vocabulary))
                losses[method].append(loss)
                with torch.inference_mode():
                    if method == "G2":
                        # Append a zero row for missing IDs, matching the existing graph policy.
                        padded = TypedEncoder(len(fit), mlp_depth=2)
                        state = model.state_dict()
                        weight = state["rater.weight"]
                        state["rater.weight"] = torch.cat((weight, weight.new_zeros(1, weight.shape[1])), dim=0)
                        padded.load_state_dict(state)
                        scores[method].append(graph_score(padded, x, test_matrices).numpy())
                        donors = padded.rater.weight[rare] / torch.from_numpy(np.sqrt(fit[rare]).astype(np.float32))[:, None]
                        prior = (unseen_counts @ padded.alpha)[:, None] * donors.mean(dim=0)
                        scores["G2_rare_prior"].append(graph_score(padded, x, test_matrices, prior).numpy())
                    else:
                        scores[method].append(model.mlp(x).squeeze(-1).sigmoid().numpy())
                print(f"{month} {window} {method} seed {seed} in {time.monotonic() - started:.1f}s", flush=True)
        scores["newest"] = [p["created_ms"].to_numpy(dtype=float)]
        support[window] = (trained, fit, has_trained)
        score_sets[window] = scores
        results[window] = {
            "training_notes": len(labels), "n_raters_with_training_labels": int(trained.sum()),
            "n_rare_rater_donors": int(rare.sum()), "loss_by_seed": losses,
            "trained_rater_rating_fraction": float(trained[mapped].mean()),
            "unseen_rater_rating_fraction": float((~known_rating).mean()),
            "snapshot_helpful": metrics(y, all_notes, scores),
            "first_helpful_by_hour_72": metrics(first_helpful, observable, scores),
            "any_unseen_rater": metrics(y, has_unseen, scores),
            "only_unseen_raters": metrics(y, has_unseen & ~has_seen, scores),
            "no_trained_rater_but_rated": metrics(y, (count > 0) & ~has_trained, scores),
        }
    short_trained, _, short_has = support["july_september"]
    long_trained, long_fit, long_has = support["march_september"]
    assert not np.any(short_trained & ~long_trained)
    rare_new = (~short_trained & long_trained & (long_fit <= RARE_MAX))[mapped]
    any_rare_new = np.bincount(note[rare_new], minlength=len(p)) > 0
    comparisons = {}
    for group, mask in (("gained_first_trained_rater", long_has & ~short_has), ("any_new_rare_trained_rater", any_rare_new)):
        comparisons[group] = {window: metrics(y, mask, scores) for window, scores in score_sets.items()}
    headroom = np.array(results["march_september"]["snapshot_helpful"]["methods"]["G2"]["captures"]) - np.array(
        results["july_september"]["snapshot_helpful"]["methods"]["G2"]["captures"])
    return {"snapshot": DECEMBER_SNAPSHOT, "month": month, "cutoff_hours": ANCHOR, "optimizer_steps": STEPS,
            "training_end_exclusive": END, "source_graphs": sources, "checkpoint_run_signature": key,
            "holdout_ratings_sha256": file_digest(ratings_path), "input_scale": "original count and mean",
            "window_results": results, "same_note_group_comparisons": comparisons,
            "extended_window_G2_gain_by_seed": headroom.tolist(), "extended_window_G2_mean_gain": float(headroom.mean())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", choices=MONTHS, default="october")
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--checkpoint-cache", type=Path, default=CODE_ROOT.parent / "data" / "training_window_followup")
    args = parser.parse_args()
    if args.month == "november" and args.ratings is None:
        parser.error("November requires an explicitly prepared ratings archive")
    ratings = args.ratings or snapshot_dir() / "ratings_pre_cutoff_48h.parquet"
    output = Path(__file__).with_name(f"training_window_{args.month}.json")
    keys = ("month", "window_results", "same_note_group_comparisons")
    check_output(output, keys)
    report = run(args.month, ratings, args.checkpoint_cache)
    check_output(output, keys)
    write_json(output, report)
    print(f"Wrote {output}", flush=True)
