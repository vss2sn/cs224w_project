"""December selection and refit. ``primary`` and ``run_queue`` call this.

The 4,000,000-edge mini-batch switch is not used. A disposable model takes one
forward, loss, backward, and optimizer step on the fit graph. If that step
fits, later runs use the full graph and count optimizer steps. If it does not,
one neighborhood-batch size is chosen before any real seed. A batch trial still
uses the original training degrees and only propagates through the queried
raters' training neighbors.
"""

from __future__ import annotations

import os
import shutil
import time
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from community_notes_early_graph_triage.config import ADAM_LR
from community_notes_early_graph_triage.data.graph import filter_edges_to_notes, forward_degrees
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_cutoff as _load
from community_notes_early_graph_triage.data.identity import cutoff_source, read_record, write_record
from community_notes_early_graph_triage.metrics import (
    SCORER_STATUS,
    align_scores,
    code_provenance,
    evaluate_by_stratum,
    evaluate_scores,
    outcome_targets,
    rating_count_bin,
    write_json,
)
from community_notes_early_graph_triage.models.relational import bind_training_graph, uses_training_raters
from community_notes_early_graph_triage.study import train  # Validation reads the legacy NOTE_BATCH at call time.
from community_notes_early_graph_triage.study.artifacts import _activate_run, artifact_lock, publish_scored_result, scored_result
from community_notes_early_graph_triage.study.graph_training import (
    compact_note_view, forward_compact, hop2_training_view, inference_batches, loss_tensors, mean_bce, set_seed,
    view_for_notes,
)
from community_notes_early_graph_triage.study.runtime import peak_memory, step_unit


INITIAL_NOTE_BATCH = 8192
MEMORY_BLOCKER = "one loss note does not fit"


class NoFittingBatch(RuntimeError):
    """Even a single loss note could not be processed on this device."""


def is_cuda_oom(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "cuda" in message and "out of memory" in message
    )


class _Attempt:
    def __init__(self, directory: Path, restarting: bool, root: Path | None = None):
        self.directory = directory
        self.restarting = restarting
        self.root = root
        self.paths = {
            root / path.relative_to(directory): path for path in sorted(directory.rglob("*.json"))
            if not path.name.startswith(".")
        } if root is not None else {}
        self.before_publish = []
        self.after_publish = []

    def stage(self, destination: Path) -> Path:
        if destination not in self.paths:
            relative = (
                destination.relative_to(self.root) if self.root is not None
                else Path(str(len(self.paths))) / destination.name
            )
            path = self.directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            self.paths[destination] = path
        return self.paths[destination]

    def write_json(self, destination: Path, payload: dict) -> None:
        write_json(self.stage(destination), payload)

    def activate(self, directory: Path, signature: str) -> None:
        destination = directory / "active_run.json"
        payload = {"run_signature": signature}
        staged = self.paths.get(destination)
        if staged is None or read_record(staged) != payload:
            self.write_json(destination, payload)

    def selection(self, destination: Path, previous: dict | None) -> dict | None:
        staged = self.paths.get(destination)
        if staged is not None:
            return read_record(staged)
        return None if self.restarting else previous

    def scored_seed(self, destination: Path, signature: str) -> dict | None:
        staged = self.paths.get(destination)
        if staged is not None:
            return scored_result(staged, staged.with_suffix(".pt"), signature=signature)
        if self.restarting:
            return None
        return scored_result(destination, destination.with_suffix(".pt"), signature=signature)

    def _publish_file(self, path: Path, destination: Path) -> None:
        if self.root is None:
            os.replace(path, destination)
        else:
            # Keep the durable staging files until the entire publication succeeds.
            with TemporaryDirectory(dir=destination.parent, prefix=".publish-") as directory:
                link = Path(directory) / path.name
                os.link(path, link)
                os.replace(link, destination)

    def publish(self) -> None:
        for action in self.before_publish:
            action()
        groups = {}
        for destination, path in self.paths.items():
            groups.setdefault(destination.parent, {})[destination] = path
        for directory, paths in groups.items():
            directory.mkdir(parents=True, exist_ok=True)
            with artifact_lock(directory):
                active = paths.pop(directory / "active_run.json", None)
                if active is not None:
                    _activate_run(directory, read_record(active)["run_signature"])
                summary = paths.pop(directory / "summary.json", None)
                for destination, path in paths.items():
                    parts = [path.with_suffix(suffix) for suffix in (".parquet", ".pt")]
                    if any(part.exists() for part in parts):
                        destination.unlink(missing_ok=True)
                    for part in parts:
                        if part.exists():
                            self._publish_file(part, destination.with_suffix(part.suffix))
                    self._publish_file(path, destination)
                if summary is not None:
                    self._publish_file(summary, directory / "summary.json")
        for action in self.after_publish:
            action()


@contextmanager
def staged_attempt(root: Path, restarting: bool = False):
    """Keep failed family generations out of the report/checkpoint paths."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".memory-attempt-", dir=root) as directory:
        attempt = _Attempt(Path(directory), restarting)
        yield attempt
        attempt.publish()


def retry_family(root, batch, largest_batch, run, *, resume_key: str | None = None):
    """On CUDA OOM, discard the attempt and start every seed in a fresh regime."""
    workspace = None if resume_key is None else root / ".memory-resume" / resume_key
    if workspace is not None:
        workspace.mkdir(parents=True, exist_ok=True)
    with nullcontext() if workspace is None else artifact_lock(workspace):
        state_path = None if workspace is None else workspace / "attempt.json"
        state = read_record(state_path) if state_path is not None else None
        if state is None:
            batch = batch() if callable(batch) else batch
            restarting = False
        else:
            batch, restarting = state["batch"], state["restarting"]
        if workspace is not None and state is None:
            leftover = workspace / f"batch-{batch}"
            if leftover.exists():
                shutil.rmtree(leftover)
        while True:
            staging = None if workspace is None else workspace / f"batch-{batch}"
            if state_path is not None:
                write_record(state_path, {"batch": batch, "restarting": restarting})
            try:
                if staging is None:
                    with staged_attempt(root, restarting) as attempt:
                        result = run(batch, attempt)
                else:
                    staging.mkdir(exist_ok=True)
                    attempt = _Attempt(staging, restarting, root)
                    result = run(batch, attempt)
                    attempt.publish()
            except RuntimeError as exc:
                if not is_cuda_oom(exc):
                    raise
            else:
                if staging is not None:
                    state_path.unlink()
                    shutil.rmtree(staging)
                return result
            # The traceback no longer holds the failed model.
            smaller = largest_batch if batch is None else batch // 2
            if staging is not None:
                if smaller:
                    write_record(state_path, {"batch": smaller, "restarting": True})
                else:
                    state_path.unlink()
                shutil.rmtree(staging)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not smaller:
                raise NoFittingBatch(MEMORY_BLOCKER)
            print(f"CUDA out of memory; restarting family at fixed batch {smaller}", flush=True)
            batch, restarting = smaller, True


def selection_cap(batch: int | None) -> int:
    return 2000 if batch is None else 50


def best_step(histories: list[list[dict]]) -> tuple[float, int]:
    """Mean loss across seeds, then the step with the lowest mean.

    An equal mean keeps the earlier step. A step that is missing from a seed,
    or recorded twice, raises ``SystemExit``.
    """
    if not histories or not histories[0]:
        raise SystemExit("validation histories contain no steps")
    by_seed = []
    for history in histories:
        losses = {}
        for item in history:
            step = item["step"]
            if step in losses:
                raise SystemExit(f"seed histories disagree at step {step}")
            losses[step] = item["loss"]
        if by_seed:
            mismatch = by_seed[0].keys() ^ losses.keys()
            if mismatch:
                raise SystemExit(f"seed histories disagree at step {min(mismatch)}")
        by_seed.append(losses)
    return min((float(np.mean([losses[step] for losses in by_seed])), step) for step in by_seed[0])


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prepare(data, pool, note_ids, fit_before_ms: int):
    degree_mask = data["note"].created_ms < fit_before_ms
    degree_view = filter_edges_to_notes(data, degree_mask)
    fit_degree, _ = forward_degrees(degree_view)
    del degree_view
    rows, labels = loss_tensors(pool, note_ids, created_before_ms=fit_before_ms)
    loss_note_mask = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
    loss_note_mask[rows] = True
    loss_degree, _ = forward_degrees(filter_edges_to_notes(data, loss_note_mask))
    return degree_mask, fit_degree, loss_degree, rows, labels


def _batch_forward(model, data, chosen, degree_mask, fit_degree, loss_degree, device):
    query = compact_note_view(data, chosen, fit_degree, loss_degree)
    if uses_training_raters(model):
        source = hop2_training_view(data, query, degree_mask, fit_degree, loss_degree)
        bind_training_graph(model, source)
    return forward_compact(model, query.to(device), chosen)


def _bce(probabilities, labels):
    return torch.nn.functional.binary_cross_entropy(probabilities.clamp(1e-6, 1 - 1e-6), labels)


def _eval_with_smaller_batches(
    evaluate, model, data, rows, fit_degree, loss_degree, device, note_batch, training_view, training_mask,
):
    """Reduce only inference memory; the fit and its batch size are unchanged."""
    local = False
    while True:
        try:
            with closing(inference_batches(
                model, data, rows, fit_degree, loss_degree, device,
                note_batch=note_batch, training_view=training_view, training_mask=training_mask if local else None,
            )) as batches:
                return evaluate(batches)
        except RuntimeError as exc:
            if not is_cuda_oom(exc) or (note_batch == 1 and (local or training_mask is None)):
                raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if training_mask is not None and not local:
            local = True
        else:
            note_batch = max(1, note_batch // 2)


def choose_batch_size(model_factory, data, degree_mask, fit_degree, loss_degree, rows, labels, device) -> int | None:
    """None means the full graph fits. Otherwise a fixed count of loss notes."""
    def once(batch: int | None) -> bool:
        try:
            model = model_factory().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
            optimizer.zero_grad()
            if batch is None:
                view = view_for_notes(data, degree_mask, fit_degree, loss_degree).to(device)
                bind_training_graph(model, view)
                probabilities = model(view)[rows.to(device)]
            else:
                probabilities = _batch_forward(model, data, rows[:batch], degree_mask, fit_degree, loss_degree, device)
            loss = _bce(probabilities, labels[: len(probabilities)].to(device))
            loss.backward()
            optimizer.step()
            return True
        except RuntimeError as exc:
            if not is_cuda_oom(exc):
                raise
            return False

    def trial(batch):
        # Release the trial frame (including activations and optimizer state)
        # before emptying the device allocator's cache.
        fits = once(batch)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return fits

    if trial(None):
        return None
    size = min(INITIAL_NOTE_BATCH, len(rows))
    while size >= 1 and not trial(size):
        size //= 2
    if size < 1:
        raise NoFittingBatch(MEMORY_BLOCKER)
    return size


def fit_steps(
    data_dir: Path,
    model_factory,
    seed: int,
    steps: int,
    fit_before_ms: int,
    batch_size: int | None,
    eval_from_ms: int | None = None,
    eval_before_ms: int | None = None,
    eval_every: int = 20,
    lr: float | None = None,
) -> dict:
    """Fit `steps` optimizer steps, or `steps` epochs when `batch_size` is set."""
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    data, note_ids, pool = _load(data_dir)
    device = _device()
    degree_mask, fit_degree, loss_degree, rows, labels = _prepare(data, pool, note_ids, fit_before_ms)
    model = model_factory().to(device)
    learning_rate = ADAM_LR if lr is None else float(lr)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    eval_rows = eval_labels = None
    if eval_from_ms is not None:
        eval_rows, eval_labels = loss_tensors(
            pool, note_ids, created_from_ms=eval_from_ms, created_before_ms=eval_before_ms
        )
    train_view = (
        view_for_notes(data, degree_mask, fit_degree, loss_degree)
        if batch_size is None or (eval_rows is not None and uses_training_raters(model)) else None
    )
    if batch_size is None:
        full_view = train_view.to(device)
        bind_training_graph(model, full_view)
        rows_device, labels_device = rows.to(device), labels.to(device)

    def validation_loss():
        if batch_size is None:
            try:
                eval_device = eval_rows.to(device)
                label_of = torch.empty(data["note"].num_nodes, device=device)
                label_of[eval_device] = eval_labels.to(device)
                return mean_bce(
                    model, data, eval_device, label_of, fit_degree, loss_degree, device, note_batch=train.NOTE_BATCH,
                )
            except RuntimeError as exc:
                if not is_cuda_oom(exc):
                    raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
        note_batch = min(train.NOTE_BATCH, batch_size) if batch_size is not None else train.NOTE_BATCH

        def loss_over(batches):
            total, offset = 0.0, 0
            for probabilities in batches:
                end = offset + len(probabilities)
                loss = _bce(probabilities, eval_labels[offset:end].to(device))
                total += float(loss.cpu()) * len(probabilities)
                offset = end
            return total / offset

        return _eval_with_smaller_batches(
            loss_over, model, data, eval_rows, fit_degree, loss_degree, device, note_batch,
            train_view, degree_mask if uses_training_raters(model) else None,
        )

    generator = torch.Generator()
    generator.manual_seed(seed)
    dev_loss = []
    model.train()
    last_loss = None
    if batch_size is None:
        for step in range(steps):
            optimizer.zero_grad()
            loss = _bce(model(full_view)[rows_device], labels_device)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            if eval_rows is not None and (step + 1) % eval_every == 0:
                value = validation_loss()
                dev_loss.append({"step": step + 1, "loss": value})
                print(f"seed {seed} step {step + 1} train {last_loss:.4f} august {value:.4f}", flush=True)
    else:
        for epoch in range(steps):
            perm = torch.randperm(len(rows), generator=generator)
            for indices in perm.split(batch_size):
                optimizer.zero_grad()
                probabilities = _batch_forward(
                    model, data, rows[indices], degree_mask, fit_degree, loss_degree, device,
                )
                loss = _bce(probabilities, labels[indices].to(device))
                loss.backward()
                optimizer.step()
                last_loss = float(loss.detach().cpu())
                del probabilities, loss
            if eval_rows is not None:
                value = validation_loss()
                dev_loss.append({"step": epoch + 1, "loss": value})
                print(f"seed {seed} epoch {epoch + 1} august {value:.4f}", flush=True)
    bind_training_graph(model, None)
    return {
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "step_unit": step_unit(batch_size),
        "lr": learning_rate,
        "final_loss": last_loss,
        "dev_loss": dev_loss,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "wall_seconds": time.perf_counter() - started,
        **peak_memory(),
        "model": model,
        "data": data,
        "note_ids": note_ids,
        "pool": pool,
        "fit_degree": fit_degree,
        "loss_degree": loss_degree,
        "device": device,
        "train_before_ms": int(fit_before_ms),
        "data_dir": data_dir,
    }


def score_holdout(fitted: dict, holdout_ms: int, out_json: Path) -> dict:
    data = fitted["data"]
    device = fitted["device"]
    model = fitted["model"]
    model.eval()
    fit_degree, loss_degree = fitted["fit_degree"], fitted["loss_degree"]
    train_mask = train_view = None
    if uses_training_raters(model):
        train_before = int(fitted["train_before_ms"])
        train_mask = data["note"].created_ms < train_before
        train_view = view_for_notes(data, train_mask, fit_degree, loss_degree)
    holdout_mask = data["note"].created_ms >= holdout_ms
    rows = holdout_mask.nonzero(as_tuple=True)[0]
    probabilities = None
    if fitted["batch_size"] is None:
        try:
            probabilities = _score_full_view(model, data, holdout_mask, rows, fit_degree, loss_degree, device, train_view)
        except RuntimeError as exc:
            if not is_cuda_oom(exc):
                raise
        if probabilities is None and device.type == "cuda":
            torch.cuda.empty_cache()
    if probabilities is None:
        note_batch = min(train.NOTE_BATCH, fitted["batch_size"] or train.NOTE_BATCH)

        def collect(batches):
            arrays = [batch.cpu().numpy() for batch in batches]
            return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)

        probabilities = _eval_with_smaller_batches(
            collect, model, data, rows, fit_degree, loss_degree, device, note_batch, train_view, train_mask,
        )
    holdout = holdout_frame(fitted["pool"])
    holdout_ids = holdout["note_id"].astype(str).to_numpy()
    scores = align_scores(np.array(fitted["note_ids"])[rows.numpy()], probabilities, holdout_ids)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    graph_index = {str(note_id): i for i, note_id in enumerate(fitted["note_ids"])}
    early_count = data["note"].x.detach().cpu().numpy()[:, 0]
    strata = rating_count_bin(np.array([early_count[graph_index[note_id]] for note_id in holdout_ids]))
    inner = model
    while hasattr(inner, "inner"):
        inner = inner.inner
    run = {"frozen_steps": fitted["steps"], "batch_size": fitted["batch_size"], "adam_lr": fitted.get("lr")}
    if hasattr(inner, "hops"):
        run["hops"] = int(inner.hops)
    embedding = getattr(inner, "rater", None)
    if embedding is not None:
        run["width"] = int(embedding.embedding_dim)
    report = {
        "interpretation": SCORER_STATUS,
        "seed": fitted["seed"],
        "steps": fitted["steps"],
        "batch_size": fitted["batch_size"],
        "wall_seconds": fitted["wall_seconds"],
        "peak_rss_kb": fitted["peak_rss_kb"],
        "peak_gpu_bytes": fitted["peak_gpu_bytes"],
        "holdout": evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=holdout_ids),
        "holdout_by_rating_count": evaluate_by_stratum(
            y_positive, y_labeled, scores, hours, strata, note_ids=holdout_ids
        ),
        "provenance": {
            **code_provenance(
                include_run=True, inputs=cutoff_source(fitted["data_dir"]) if fitted.get("data_dir") else None, **run,
            ),
            "seed": int(fitted["seed"]),
        },
    }
    checkpoint = {"state_dict": fitted["state_dict"], "seed": fitted["seed"], "steps": fitted["steps"]}
    if getattr(inner, "age_hours", None) is not None:
        report["constant_age_hours"] = float(inner.age_hours)
        report["interpretation"] += " Every note receives the same cutoff age in this fit."
        checkpoint["constant_age_hours"] = report["constant_age_hours"]
    for key in ("lr", "mlp_depth", "step_unit"):
        if key in fitted:
            report[key] = fitted[key]
            checkpoint[key] = fitted[key]
    publish_scored_result(
        out_json, report, holdout["note_id"], scores,
        (out_json.with_suffix(".pt"), lambda path: torch.save(checkpoint, path)),
        signature=fitted.get("run_signature"), graph=fitted.get("graph_signature"),
        dependency=fitted.get("dependency_signature"),
    )
    return report


def _score_full_view(model, data, holdout_mask, rows, fit_degree, loss_degree, device, train_view):
    if train_view is not None:
        bind_training_graph(model, train_view)
    try:
        view = view_for_notes(data, holdout_mask, fit_degree, loss_degree).to(device)
        with torch.no_grad():
            return model(view)[rows.to(device)].cpu().numpy()
    finally:
        if train_view is not None:
            bind_training_graph(model, None)
