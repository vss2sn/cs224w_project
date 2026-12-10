"""Ranking metrics for the rater work queue.

The pool is every note still Needs More Ratings at the cutoff. A positive is
a note that later ends Currently Rated Helpful. K is a fraction of that pool,
matching the proposal's budgets of 1–10%.

Two average-precision numbers are reported because they answer different
questions:

- ``auprc_labeled`` ranks positives against notes whose snapshot status is Not
  Helpful and whose history has no recorded Helpful status. Dropped, returned,
  and still-unresolved notes are left out of this list.
- ``auprc_pool`` ranks the whole pool and treats every non-positive as 0. The
  base rate is the share of the pool that ends Helpful.

Recall@K and NDCG@K always use the whole pool. Recall's denominator is the
number of positives, so a slot spent on an unresolved note lowers recall.

Ties are not broken by file order. Recall@K is the expected count when the
slots on a tied boundary are drawn uniformly. NDCG@K with a tie of more than
one note is the mean of 32 shuffles from seed 0. Median hours uses a seeded
hash of the note id. Sorting the id would prefer older notes, because a
Community Notes id encodes creation time.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from community_notes_early_graph_triage.data.identity import write_record
from community_notes_early_graph_triage.data.labels import NEGATIVE, POSITIVE

POOL_FRACTIONS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)

SCORER_STATUS = (
    "Recall@K is the share of notes whose snapshot status is CRH. "
    "It is not a measure of usefulness to readers, and it is not a count of notes that stayed Helpful."
)


def outcome_targets(pool: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive, labeled-pair, and hours arrays for evaluate_scores.

    ``y_labeled`` is 1 for positives, 0 for negatives, and -1 for every other outcome.
    """
    outcome = pool["outcome"].to_numpy()
    y_positive = (outcome == POSITIVE).astype(np.int8)
    y_labeled = np.full(len(pool), -1, dtype=np.int8)
    y_labeled[outcome == POSITIVE] = 1
    y_labeled[outcome == NEGATIVE] = 0
    hours = pool["hours_to_resolution"].to_numpy(dtype=np.float64)
    return y_positive, y_labeled, hours


def align_scores(graph_note_ids: np.ndarray, scores: np.ndarray, pool_note_ids: np.ndarray) -> np.ndarray:
    """Place graph-order scores onto pool rows by note_id.

    Graph order includes notes that had already left Needs More Ratings, so it
    is not pool order. A degree-0 note still has a score and is kept.
    """
    index = {note_id: i for i, note_id in enumerate(graph_note_ids)}
    out = np.empty(len(pool_note_ids), dtype=np.float64)
    for i, note_id in enumerate(pool_note_ids):
        try:
            out[i] = scores[index[str(note_id)]]
        except KeyError as exc:
            raise KeyError(f"pool note {note_id} is missing from the graph") from exc
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def write_json(path: Path, payload: dict) -> None:
    write_record(path, _jsonable(payload))


RATING_COUNT_BINS = ("0", "1", "2-4", "5-9", "10+")
SPARSE_BINS = ("0", "1", "2-4", "5-9")
SPARSE_LABEL = "<10"
SUBGROUP_BUDGETS = (0.01, 0.05, 0.10)


def rating_count_bin(counts: np.ndarray) -> np.ndarray:
    """Bins for the early-rating-count stratification: 0, 1, 2-4, 5-9, and 10+."""
    counts = np.asarray(counts)
    bins = np.full(counts.shape, "10+", dtype=object)
    bins[counts <= 0] = "0"
    bins[counts == 1] = "1"
    bins[(counts >= 2) & (counts <= 4)] = "2-4"
    bins[(counts >= 5) & (counts <= 9)] = "5-9"
    return bins


def sparse_rating_mask(strata: np.ndarray) -> np.ndarray:
    """True for notes with fewer than 10 early ratings."""
    strata = np.asarray(strata)
    return np.isin(strata, SPARSE_BINS)


def attribute_captures_by_bin(
    scores: np.ndarray,
    y_true: np.ndarray,
    strata: np.ndarray,
    k: int,
    *,
    bin_order: tuple[str, ...] = RATING_COUNT_BINS,
) -> dict:
    """Decompose full-queue expected positives at global K by rating-count bin.

    Notes strictly above the boundary score contribute fully. Notes on the
    tied boundary contribute ``slots / n_tie`` each under the same uniform draw
    used by ``tie_capture``. Bin totals therefore sum to the full-queue expected
    capture.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(np.int8)
    strata = np.asarray(strata)
    captured = tie_capture(scores, y_true, k)
    total_positive = int(y_true.sum())
    n_pool = int(len(y_true))
    k = min(int(k), n_pool)
    if k <= 0:
        empty = {
            name: {
                "n_notes": int((strata == name).sum()),
                "n_positive": int(y_true[strata == name].sum()),
                "positives_expected": 0.0,
            }
            for name in bin_order
        }
        return {
            "k": 0,
            "n_pool": n_pool,
            "n_positive": total_positive,
            "positives_expected": 0.0,
            "by_bin": empty,
        }
    boundary = captured["boundary_score"]
    above = scores > boundary
    tied = scores == boundary
    n_tie = int(tied.sum())
    slots = int(captured["slots_from_tie"])
    by_bin = {}
    for name in bin_order:
        mask = strata == name
        pos_above = float(y_true[above & mask].sum())
        pos_tie = float(y_true[tied & mask].sum())
        expected = pos_above + (slots * pos_tie / n_tie if n_tie else 0.0)
        by_bin[name] = {
            "n_notes": int(mask.sum()),
            "n_positive": int(y_true[mask].sum()),
            "positives_expected": float(expected),
        }
    return {
        "k": k,
        "n_pool": n_pool,
        "n_positive": total_positive,
        "positives_expected": float(captured["positives_expected"]),
        "boundary_score": captured["boundary_score"],
        "n_tied": captured["n_tied"],
        "slots_from_tie": captured["slots_from_tie"],
        "by_bin": by_bin,
    }


def evaluate_group_ranking(
    y_positive: np.ndarray,
    y_labeled: np.ndarray,
    scores: np.ndarray,
    hours: np.ndarray,
    mask: np.ndarray,
    *,
    fractions: tuple[float, ...] = SUBGROUP_BUDGETS,
    note_ids: np.ndarray | None = None,
    group: str | None = None,
) -> dict:
    """Rank only inside ``mask``; K is a fraction of the masked pool size."""
    mask = np.asarray(mask, dtype=bool)
    ids = None if note_ids is None else np.asarray(note_ids)[mask]
    report = evaluate_scores(
        y_positive[mask],
        y_labeled[mask],
        scores[mask],
        hours[mask],
        fractions,
        note_ids=ids,
    )
    if group is not None:
        report["group"] = group
    return report


def note_tie_break(note_ids: pd.Series) -> np.ndarray:
    """Seeded hash of the note id, for median hours and for a unique top K.

    The id is a snowflake, so the smaller id is the older note. This hash does
    not follow that order. Recall does not use it: a tied boundary is the
    expected count. NDCG uses it only when the boundary tie has one note.
    """
    codes = np.empty(len(note_ids), dtype=np.int64)
    for i, note_id in enumerate(note_ids.astype(str)):
        digest = hashlib.sha256(b"cn-tie-0\0" + note_id.encode()).digest()
        codes[i] = int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF
    return codes


def _order(scores: np.ndarray, tie_break: np.ndarray | None = None) -> np.ndarray:
    """Higher score first. Ties break by `tie_break`, which defaults to row index."""
    scores = np.asarray(scores, dtype=np.float64)
    if tie_break is None:
        tie_break = np.arange(len(scores))
    return np.lexsort((np.asarray(tie_break), -scores))


def tie_capture(scores: np.ndarray, y_true: np.ndarray, k: int) -> dict:
    """How many positives the top K can hold when the boundary score is tied.

    The expected count draws the remaining slots uniformly from the tie.
    The min and max are the worst and best subsets of that same tie.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("ranking scores must be finite")
    y_true = np.asarray(y_true).astype(np.int8)
    k = min(int(k), len(scores))
    if k <= 0:
        return {
            "boundary_score": None,
            "n_tied": 0,
            "slots_from_tie": 0,
            "positives_min": 0,
            "positives_max": 0,
            "positives_expected": 0.0,
        }
    boundary = float(np.partition(scores, len(scores) - k)[len(scores) - k])
    above = scores > boundary
    tied = scores == boundary
    n_above = int(above.sum())
    n_tie = int(tied.sum())
    slots = k - n_above
    pos_above = int(y_true[above].sum())
    pos_tie = int(y_true[tied].sum())
    expected = pos_above + (slots * pos_tie / n_tie if n_tie else 0.0)
    low = pos_above + max(0, slots - (n_tie - pos_tie))
    high = pos_above + min(slots, pos_tie)
    return {
        "boundary_score": boundary,
        "n_tied": n_tie,
        "slots_from_tie": int(slots),
        "positives_min": int(low),
        "positives_max": int(high),
        "positives_expected": float(expected),
    }


def _k_for(n_pool: int, fraction: float) -> int:
    return max(1, int(round(fraction * n_pool)))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int8)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    return float(average_precision_score(y_true, np.asarray(scores, dtype=np.float64)))


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Expected recall when a tied boundary is broken uniformly at random."""
    y_true = np.asarray(y_true).astype(np.int8)
    total = int(y_true.sum())
    if total == 0:
        return float("nan")
    return tie_capture(scores, y_true, k)["positives_expected"] / total


def _ndcg_from_order(y_true: np.ndarray, order: np.ndarray, k: int) -> float:
    gained = y_true[order][:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gained * discounts))
    n_rel = int(y_true.sum())
    idcg = float(np.sum(discounts[: min(n_rel, k)]))
    return dcg / idcg


def ndcg_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
    tie_break: np.ndarray | None = None,
    tie_keys: np.ndarray | None = None,
) -> float:
    """Binary NDCG@K. Every tied group, including ties above the boundary, uses the same keys."""
    y_true = np.asarray(y_true).astype(np.float64)
    k = min(int(k), len(y_true))
    n_rel = int(y_true.sum())
    if k <= 0 or n_rel == 0:
        return float("nan")
    if tie_keys is None:
        captured = tie_capture(scores, y_true, k)
        if captured["n_tied"] <= 1:
            return _ndcg_from_order(y_true, _order(scores, tie_break), k)
        rng = np.random.default_rng(0)
        samples = [
            _ndcg_from_order(y_true, _order(scores, rng.random(len(scores))), k) for _ in range(32)
        ]
        return float(np.mean(samples))
    samples = [_ndcg_from_order(y_true, _order(scores, tie_keys[draw]), k) for draw in range(tie_keys.shape[0])]
    return float(np.mean(samples))


def draw_tie_keys(note_ids: np.ndarray, n_draws: int = 32, evaluation_seed: int = 0) -> np.ndarray:
    """Full-pool tie keys. Row d, column i is a hash of (evaluation_seed, d, note_id).

    Reordering rows does not change a note's key. The same vectors are reused
    for recall draw-means, median hours, NDCG, and replay.
    """
    note_ids = np.asarray(note_ids).astype(str)
    keys = np.empty((n_draws, len(note_ids)), dtype=np.int64)
    for i, note_id in enumerate(note_ids):
        for draw in range(n_draws):
            payload = f"{evaluation_seed}\0{draw}\0{note_id}".encode()
            digest = hashlib.sha256(payload).digest()
            keys[draw, i] = int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF
    return keys


def positives_and_hours_at_k(
    y_true: np.ndarray,
    hours: np.ndarray,
    scores: np.ndarray,
    k: int,
    tie_break: np.ndarray | None = None,
    tie_keys: np.ndarray | None = None,
) -> tuple[int, float | None, dict]:
    """Positives in the top K, and the mean of defined draw-medians.

    A missing hour among captured positives is skipped. If a draw captured no
    positive with a finite primary hour, that draw is undefined. If every draw
    is undefined, the reported median is null.
    """
    y_true = np.asarray(y_true).astype(np.int8)
    hours = np.asarray(hours, dtype=np.float64)
    k = min(int(k), len(y_true))
    if tie_keys is None:
        chosen = _order(scores, tie_break)[:k]
        captured = chosen[y_true[chosen] == 1]
        finite = captured[np.isfinite(hours[captured])] if len(captured) else captured
        median = None if len(finite) == 0 else float(np.median(hours[finite]))
        return int(len(captured)), median, {
            "n_draws_defined": 0 if median is None else 1,
            "n_captured_missing_hours": int(len(captured) - len(finite)),
            "recall_draw_mean": None,
        }
    draw_counts = []
    draw_medians = []
    missing = 0
    for draw in range(tie_keys.shape[0]):
        chosen = _order(scores, tie_keys[draw])[:k]
        captured = chosen[y_true[chosen] == 1]
        draw_counts.append(int(len(captured)))
        finite = captured[np.isfinite(hours[captured])] if len(captured) else captured
        missing += int(len(captured) - len(finite))
        if len(finite):
            draw_medians.append(float(np.median(hours[finite])))
    median = None if not draw_medians else float(np.mean(draw_medians))
    return int(np.mean(draw_counts)) if draw_counts else 0, median, {
        "n_draws_defined": int(len(draw_medians)),
        "n_captured_missing_hours": int(missing),
        "recall_draw_mean": float(np.mean(draw_counts)) if draw_counts else None,
    }


def evaluate_scores(
    y_positive: np.ndarray,
    y_labeled: np.ndarray,
    scores: np.ndarray,
    hours: np.ndarray,
    fractions: tuple[float, ...] = POOL_FRACTIONS,
    tie_break: np.ndarray | None = None,
    note_ids: np.ndarray | None = None,
) -> dict:
    """Metrics for one score vector.

    ``y_positive`` is 1 for notes that end Helpful, else 0, on the full pool.
    ``y_labeled`` is 1 for positives, 0 for negatives, and -1 for notes left
    out of the labeled-pair average precision (dropped, returned, unresolved).
    Recall is the expected count under a uniform draw from a tied boundary.
    Median hours uses ``tie_break``. Callers pass ``note_tie_break``, a seeded
    hash of the note id, so equal scores do not sort older notes first.
    """
    y_positive = np.asarray(y_positive).astype(np.int8)
    y_labeled = np.asarray(y_labeled).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    hours = np.asarray(hours, dtype=np.float64)
    tie_keys = None if note_ids is None else draw_tie_keys(note_ids)
    n_pool = int(len(y_positive))
    labeled = y_labeled >= 0
    total_positive = int(y_positive.sum())
    at_frac = {}
    for fraction in fractions:
        k = _k_for(n_pool, fraction)
        captured = tie_capture(scores, y_positive, k)
        _n_pos, median_hours, hour_detail = positives_and_hours_at_k(
            y_positive, hours, scores, k, tie_break, tie_keys
        )
        expected = captured["positives_expected"]
        at_frac[f"{fraction:.2f}"] = {
            "k": k,
            "recall": expected / total_positive if total_positive else None,
            "recall_min": captured["positives_min"] / total_positive if total_positive else None,
            "recall_max": captured["positives_max"] / total_positive if total_positive else None,
            "ndcg": ndcg_at_k(y_positive, scores, k, tie_break, tie_keys),
            "positives_captured": expected,
            "positives_captured_min": captured["positives_min"],
            "positives_captured_max": captured["positives_max"],
            "n_tied_at_boundary": captured["n_tied"],
            "median_hours_among_captured": median_hours,
            "n_draws_defined": hour_detail["n_draws_defined"],
            "n_captured_missing_hours": hour_detail["n_captured_missing_hours"],
            "positives_captured_draw_mean": hour_detail["recall_draw_mean"],
            # Legacy key: this is a count, not a recall fraction.
            "recall_draw_mean": hour_detail["recall_draw_mean"],
        }
    return {
        "n_pool": n_pool,
        "n_positive": int(y_positive.sum()),
        "n_labeled_pair": int(labeled.sum()),
        "auprc_labeled": average_precision(y_labeled[labeled], scores[labeled]),
        "auprc_pool": average_precision(y_positive, scores),
        "at_frac": at_frac,
    }


def evaluate_by_stratum(
    y_positive: np.ndarray,
    y_labeled: np.ndarray,
    scores: np.ndarray,
    hours: np.ndarray,
    strata: np.ndarray,
    fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
    tie_break: np.ndarray | None = None,
    note_ids: np.ndarray | None = None,
) -> dict:
    """Same metrics inside each early-rating-count bin. K is a fraction of the bin.

    ``note_ids`` selects the same 32 note-id draws as the full-pool metrics.
    A bin then breaks ties the same way NDCG and median hours do on the queue.
    """
    strata = np.asarray(strata)
    if tie_break is not None:
        tie_break = np.asarray(tie_break)
    if note_ids is not None:
        note_ids = np.asarray(note_ids)
    out = {}
    for name in sorted(set(strata.tolist())):
        mask = strata == name
        out[str(name)] = evaluate_scores(
            y_positive[mask],
            y_labeled[mask],
            scores[mask],
            hours[mask],
            fractions,
            None if tie_break is None else tie_break[mask],
            None if note_ids is None else note_ids[mask],
        )
    return out


def code_provenance(
    *,
    frozen_steps: int | None = None,
    hops: int | None = None,
    width: int | None = None,
    batch_size: int | None = None,
    adam_lr: float | None = None,
    include_run: bool = False,
    inputs: dict | None = None,
) -> dict:
    """Git revision and a hash of this package, so a metric file names the code that wrote it.

    The hash covers Python files recursively in sorted package-relative POSIX path order.
    ``encoder_steps`` stays the milestone default. Pass ``include_run`` from a
    fit so the file also records that run's step count, width, hops, and batch
    size. ``batch_size`` null means the full graph. Input hashes must come
    from the caller's actual inputs, not manifests found by proximity.
    """
    from community_notes_early_graph_triage.config import ADAM_LR, ENCODER_HOPS, ENCODER_STEPS, ENCODER_WIDTH, SEED

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    paths = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.py") if path.is_file())
    for relative in paths:
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((root / relative).read_bytes())
    repo = root.parent
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    payload = {
        "git_head": head.stdout.strip() if head.returncode == 0 else None,
        "cn_sha256": digest.hexdigest(),
        "seed": SEED,
        "adam_lr": ADAM_LR if adam_lr is None else float(adam_lr),
        "encoder_width": ENCODER_WIDTH,
        "encoder_hops": ENCODER_HOPS,
        "encoder_steps": ENCODER_STEPS,
        "encoder_steps_role": (
            "milestone default stored in config.py; a final fit's step count is that run's frozen_steps"
        ),
    }
    if inputs:
        payload["inputs"] = inputs
    if include_run:
        payload["run"] = {
            "frozen_steps": None if frozen_steps is None else int(frozen_steps),
            "hops": None if hops is None else int(hops),
            "width": None if width is None else int(width),
            "batch_size": None if batch_size is None else int(batch_size),
        }
    return payload
