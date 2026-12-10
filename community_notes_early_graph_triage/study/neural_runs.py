"""Relational selection and cutoff or month neural refits."""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.graph_files import load_cutoff as _load
from community_notes_early_graph_triage.data.identity import cutoff_source
from community_notes_early_graph_triage.metrics import code_provenance
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead, ExtraFeatures
from community_notes_early_graph_triage.models.relational import RelationalEncoder
from community_notes_early_graph_triage.paths import graph_dir as _data, ms as _ms, result_dir as _out
from community_notes_early_graph_triage.study.artifacts import activate_run, scored_result, write_run_summary
from community_notes_early_graph_triage.study.baseline_runs import score_baselines
from community_notes_early_graph_triage.study.factor_runs import run_factors
from community_notes_early_graph_triage.study.fit import (
    INITIAL_NOTE_BATCH, MEMORY_BLOCKER, NoFittingBatch, _prepare, best_step, choose_batch_size, fit_steps,
    is_cuda_oom, retry_family, score_holdout, selection_cap, staged_attempt,
)
from community_notes_early_graph_triage.study.graph_training import loss_tensors
from community_notes_early_graph_triage.study.runtime import (
    NEURAL_LIMIT_S, recall_at_one_percent, record_timing_stop, step_unit, summarize_seeds,
)
from community_notes_early_graph_triage.study.signatures import (
    RELATIONAL_CONFIGS, graph_signature, load_selection, model_signature, publish_selection, require_selection, run_signature,
)


def relational_factory(n_raters: int, hops: int, width: int, n_features: int = 2, shared: bool = False, extra=None):
    """R is always a RelationalEncoder. TypedEncoder is a different head."""

    def make():
        model = RelationalEncoder(
            n_raters, width=width, hops=hops, n_features=n_features, shared_positive_alpha=shared
        )
        if extra is None:
            return model
        return ExtraFeatures(model, extra)

    return make


def _family_keys(data_dir, factory, steps, fit_before, score_from, batch, family):
    graph = graph_signature(data_dir)
    signature = run_signature(
        graph, family, steps=steps, batch=batch, fit_before=fit_before, score_from=score_from,
        model=model_signature(factory),
    )
    return graph, signature


def _refit_family(
    data_dir: Path, out_dir: Path, factory, steps: int, fit_before: int, score_from: int,
    batch, seeds, family: str, limit: float, *, attempt=None, reuse=True, keys=None,
) -> None:
    recalls = []
    graph, signature = keys or _family_keys(data_dir, factory, steps, fit_before, score_from, batch, family)
    if attempt is None:
        activate_run(out_dir, signature)
    else:
        attempt.activate(out_dir, signature)
        reuse = reuse and not attempt.restarting
    for seed in seeds:
        destination = out_dir / f"seed_{seed}.json"
        existing = scored_result(destination, destination.with_suffix(".pt"), signature=signature) if reuse else None
        if existing is not None:
            recalls.append(recall_at_one_percent(existing))
            print(f"{family} seed {seed} kept {recalls[-1]}", flush=True)
            continue
        started = time.perf_counter()
        fitted = fit_steps(data_dir, factory, seed, steps, fit_before, batch)
        fitted.update(run_signature=signature, graph_signature=graph)
        report = score_holdout(fitted, score_from, destination if attempt is None else attempt.stage(destination))
        wall = time.perf_counter() - started
        recalls.append(recall_at_one_percent(report))
        print(f"{family} seed {seed} recall@1% {recalls[-1]} wall {wall:.1f}s", flush=True)
        del fitted
        if wall > limit and seed != list(seeds)[-1]:
            stop = partial(record_timing_stop, family, seed, wall, limit, "later seeds of this family are not started")
            if attempt is None:
                stop()
            else:
                attempt.after_publish.append(stop)
            break
    summary = summarize_seeds(recalls, metric="recall_at_0.01", frozen_steps=steps, batch_size=batch)
    if attempt is None:
        write_run_summary(out_dir, summary, signature)
    else:
        attempt.write_json(out_dir / "summary.json", summary)


def _refit_frozen(data_dir, out_dir, factory, steps, fit_before, score_from, batch, seeds, family, limit):
    """A cutoff inherits its count *and unit*; it cannot reselect on OOM."""
    try:
        with staged_attempt(results_root()) as attempt:
            _refit_family(
                data_dir, out_dir, factory, steps, fit_before, score_from, batch, seeds, family, limit, attempt=attempt,
            )
    except RuntimeError as exc:
        if not is_cuda_oom(exc):
            raise
    else:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    signature = run_signature(graph_signature(data_dir), family, status="not run", blocker="inherited CUDA regime")
    activate_run(out_dir, signature, summary={
        "status": "not run", "blocker": "CUDA out of memory in inherited regime", "batch_size": batch,
    })


def run_relational(window: str = "2026-07-01") -> None:
    """August grid for R, then the September refit and the untyped ablation."""
    data_dir = _data(window, 12)
    out = _out(window, 12)
    data, note_ids, pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aug, sep = _ms("2026-08-01"), _ms("2026-09-01")
    configs = RELATIONAL_CONFIGS
    selection_path = results_root() / "selection_R.json"
    selection_key = run_signature(graph_signature(data_dir), "relational-selection", configs=configs)
    previous = load_selection(selection_path, selection_key)
    if previous is not None and previous.get("blocker") == MEMORY_BLOCKER:
        previous = None

    def blocked():
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for name in ("R", "untyped"):
            activate_run(out / name, run_signature(selection_key, name, status="not run"), summary=payload)

    if previous is not None and previous.get("status") == "not run":
        for name in ("R", "untyped"):
            payload = {"status": "not run", "blocker": previous.get("blocker", "R selection")}
            activate_run(out / name, run_signature(selection_key, name, status="not run"), summary=payload)
        return
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=sep)[0]))
    try:
        batch = previous["batch_size"] if previous is not None else choose_batch_size(
            lambda: RelationalEncoder(n_raters, width=32, hops=2), data, *_prepare(data, pool, note_ids, sep), device,
        )
    except NoFittingBatch:
        blocked()
        return
    del data

    def select(batch, attempt):
        if previous is not None and not attempt.restarting:
            return previous
        cap = selection_cap(batch)
        histories = {}
        best = []
        for hops, width in configs:
            seed_hist = []
            for seed in (0, 1, 2):
                started = time.perf_counter()
                fitted = fit_steps(
                    data_dir,
                    relational_factory(n_raters, hops, width),
                    seed,
                    cap,
                    aug,
                    batch,
                    eval_from_ms=aug,
                    eval_before_ms=sep,
                )
                wall = time.perf_counter() - started
                seed_hist.append(fitted["dev_loss"])
                del fitted
                print(f"R select hops {hops} width {width} seed {seed} wall {wall:.1f}s", flush=True)
                if wall > NEURAL_LIMIT_S:
                    attempt.after_publish.append(partial(
                        record_timing_stop, f"R-select-{hops}-{width}", seed, wall, NEURAL_LIMIT_S,
                        "remaining R selection seeds are not started",
                    ))
                    break
            if len(seed_hist) < 3:
                continue
            histories[f"{hops}-{width}"] = seed_hist
            loss, step = best_step(seed_hist)
            best.append((loss, step, hops, width))
        if not best:
            selection = {"status": "not run", "blocker": "timing", "batch_size": batch}
            attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
            print("R not run", flush=True)
            return selection
        loss, step, hops, width = min(best)
        selection = {
            "status": "done",
            "hops": hops,
            "width": width,
            "frozen_steps": step,
            "august_loss": loss,
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "step_unit": step_unit(batch),
            "cap": cap,
            "candidates": [{"loss": item[0], "steps": item[1], "hops": item[2], "width": item[3]} for item in best],
            "histories": histories,
            "provenance": code_provenance(
                include_run=True, frozen_steps=step, hops=hops, width=width, batch_size=batch, inputs=cutoff_source(data_dir),
            ),
        }
        attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
        print(f"selected R hops {hops} width {width} steps {step}", flush=True)
        return selection

    def run(batch, attempt):
        selection = select(batch, attempt)
        if selection.get("status") == "not run":
            for name in ("R", "untyped"):
                attempt.activate(out / name, run_signature(selection_key, name, status="not run"))
                attempt.write_json(out / name / "summary.json", {"status": "not run", "blocker": selection["blocker"]})
            return
        hops, width, steps = int(selection["hops"]), int(selection["width"]), int(selection["frozen_steps"])
        families = []
        for name, shared in (("R", False), ("untyped", True)):
            factory = relational_factory(n_raters, hops, width, shared=shared)
            keys = _family_keys(data_dir, factory, steps, sep, sep, batch, name)
            attempt.activate(out / name, keys[1])
            families.append((name, factory, keys))
        for name, factory, keys in families:
            _refit_family(
                data_dir, out / name, factory, steps, sep, sep, batch, range(5), name,
                NEURAL_LIMIT_S, attempt=attempt, reuse=previous is not None, keys=keys,
            )

    try:
        retry_family(results_root(), batch, largest_batch, run)
    except NoFittingBatch:
        blocked()


def run_cutoff_refits(with_factors: bool = True) -> None:
    selection_key = run_signature(graph_signature(_data("2026-07-01", 12)), "primary-selection")
    selection = require_selection(results_root() / "selection.json", selection_key, "community_notes_early_graph_triage.primary")
    blocked = selection.get("status") == "not run"
    batch = selection.get("batch_size")
    sep = _ms("2026-09-01")
    for cutoff in (6, 24, 48):
        data_dir = _data("2026-07-01", cutoff)
        if not (data_dir / "hetero_graph.pt").exists():
            print(f"missing {data_dir}", flush=True)
            continue
        out = _out("2026-07-01", cutoff)
        if blocked:
            for name in ("G", "H", "ageG"):
                signature = run_signature(selection_key, f"cutoff{cutoff}-{name}", status="not run")
                payload = {"status": "not run", "blocker": selection.get("blocker", "G selection")}
                activate_run(out / name, signature, summary=payload)
        else:
            data, _note_ids, _pool = _load(data_dir)
            n_raters = int(data["rater"].num_nodes)
            del data
            for name, factory in (
                ("G", lambda n=n_raters: TypedEncoder(n)),
                ("H", CountMeanHead),
                ("ageG", lambda n=n_raters, h=cutoff: TypedEncoder(n, age_hours=h)),
            ):
                _refit_frozen(
                    data_dir, out / name, factory, int(selection["frozen_steps"]), sep, sep, batch, range(5),
                    f"cutoff{cutoff}-{name}", NEURAL_LIMIT_S,
                )
        score_baselines("2026-07-01", cutoff)
        if with_factors:
            run_factors("2026-07-01", cutoff, "2026-09-01", extras=False)
    if blocked:
        age_folder = _out("2026-07-01", 12) / "ageG"
        activate_run(age_folder, run_signature(selection_key, "cutoff12-ageG", status="not run"), summary={
            "status": "not run", "blocker": selection.get("blocker", "G selection"),
        })
        return
    data_dir = _data("2026-07-01", 12)
    data, _ids, _pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    del data
    _refit_frozen(
        data_dir,
        _out("2026-07-01", 12) / "ageG",
        lambda n=n_raters: TypedEncoder(n, age_hours=12),
        int(selection["frozen_steps"]),
        sep,
        sep,
        batch,
        range(5),
        "cutoff12-ageG",
        NEURAL_LIMIT_S,
    )


def run_month(window: str, select_fit_before: str, select_eval_from: str, select_eval_before: str, refit_before: str, score_from: str, with_factors: bool = True) -> None:
    data_dir = _data(window, 12)
    data, note_ids, pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selection_path = results_root() / window / "selection.json"
    selection_key = run_signature(
        graph_signature(data_dir), "month-selection", fit_before=select_fit_before, eval_from=select_eval_from,
        eval_before=select_eval_before, refit_before=refit_before,
    )
    previous = load_selection(selection_path, selection_key)
    out = _out(window, 12)
    fit_before, score_ms = _ms(refit_before), _ms(score_from)
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=fit_before)[0]))

    def blocked():
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for name in ("G", "H"):
            activate_run(out / name, run_signature(selection_key, f"{window}-{name}", status="not run"), summary=payload)

    def select(batch, attempt):
        if previous is not None and not attempt.restarting:
            return int(previous["frozen_steps"])
        cap = selection_cap(batch)
        histories = []
        for seed in (0, 1, 2):
            fitted = fit_steps(
                data_dir, lambda: TypedEncoder(n_raters), seed, cap, _ms(select_fit_before), batch,
                eval_from_ms=_ms(select_eval_from), eval_before_ms=_ms(select_eval_before),
            )
            histories.append(fitted["dev_loss"])
            del fitted
        _loss, steps = best_step(histories)
        selection = {
            "frozen_steps": steps, "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch, "step_unit": step_unit(batch), "cap": cap, "august_losses": histories, "n_raters": n_raters,
        }
        attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
        print(f"{window} selected {steps}", flush=True)
        return steps

    def run(batch, attempt):
        steps = select(batch, attempt)
        families = []
        for name, factory in (("G", lambda: TypedEncoder(n_raters)), ("H", CountMeanHead)):
            family = f"{window}-{name}"
            keys = _family_keys(data_dir, factory, steps, fit_before, score_ms, batch, family)
            attempt.activate(out / name, keys[1])
            families.append((name, factory, family, keys))
        for name, factory, family, keys in families:
            _refit_family(
                data_dir, out / name, factory, steps, fit_before, score_ms, batch, range(5),
                family, NEURAL_LIMIT_S, attempt=attempt, reuse=previous is not None, keys=keys,
            )

    if previous is not None and previous.get("status") == "not run":
        previous = None
    try:
        batch = previous["batch_size"] if previous is not None else choose_batch_size(
            lambda: TypedEncoder(n_raters), data, *_prepare(data, pool, note_ids, fit_before), device,
        )
        del data
        retry_family(results_root(), batch, largest_batch, run)
    except NoFittingBatch:
        blocked()
    score_baselines(window, 12)
    if with_factors:
        run_factors(window, 12, score_from, extras=False)
