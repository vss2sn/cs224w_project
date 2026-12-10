"""Guards against stale inputs, bad checkpoints, and unsafe October completion."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.data.identity import file_digest, write_record
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import graph_dir
from community_notes_early_graph_triage.report import assemble
from community_notes_early_graph_triage.study import archive_map, october, verify_mlp
from community_notes_early_graph_triage.study.archive_map import (
    SEEDS,
    VERIFIED_DEPTH,
    dependent_keys_for_fingerprint_change,
    method_allows_unsigned,
    method_source_dir,
    update_run_manifest,
    validate_seed_bundle,
)
from community_notes_early_graph_triage.study.artifacts import activate_run
from community_notes_early_graph_triage.study.signatures import graph_signature

SEPTEMBER_NEURAL = ("G_mlp1", "G_mlp2", "H_mlp2", "C_mlp2", "G_mean_mlp2")


def _write_parquet(path, note_ids=("a", "b"), scores=(0.1, 0.2)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"note_id": list(note_ids), "score": list(scores)}).to_parquet(path)


def _seed_bundle(
    directory,
    seed: int,
    *,
    graph: str,
    run_signature: str,
    state_dict,
    depth: int | None = 2,
    steps: int = 480,
    batch_size=None,
    step_unit: str | None = "optimizer_step",
    with_digests: bool = True,
    ckpt_extra: dict | None = None,
):
    directory.mkdir(parents=True, exist_ok=True)
    activate_run(directory, run_signature)
    report_path = directory / f"seed_{seed}.json"
    score_path = directory / f"seed_{seed}.parquet"
    checkpoint_path = directory / f"seed_{seed}.pt"
    _write_parquet(score_path)
    ckpt = {"seed": seed, "steps": steps}
    if state_dict is not None:
        ckpt["state_dict"] = state_dict
    if batch_size is not Ellipsis:
        ckpt["batch_size"] = batch_size
    if step_unit is not None:
        ckpt["step_unit"] = step_unit
    if depth is not None and state_dict is not None:
        ckpt["mlp_depth"] = depth
    if ckpt_extra:
        ckpt.update(ckpt_extra)
    torch.save(ckpt, checkpoint_path)

    report = {
        "seed": seed,
        "steps": steps,
        "batch_size": None if batch_size is Ellipsis else batch_size,
        "graph_signature": graph,
        "run_signature": run_signature,
        "holdout": {
            "at_frac": {
                "0.01": {"recall": 0.0},
                "0.05": {"recall": 0.0},
                "0.10": {"recall": 0.0},
            }
        },
    }
    if step_unit is not None:
        report["step_unit"] = step_unit
    if depth is not None:
        report["mlp_depth"] = depth
    if with_digests:
        report["artifact_sha256"] = {
            score_path.name: file_digest(score_path),
            checkpoint_path.name: file_digest(checkpoint_path),
        }
    write_record(report_path, report)
    return report_path


def _refresh_digests(directory, seed: int) -> None:
    report_path = directory / f"seed_{seed}.json"
    report = json.loads(report_path.read_text())
    report["artifact_sha256"] = {
        f"seed_{seed}.parquet": file_digest(directory / f"seed_{seed}.parquet"),
        f"seed_{seed}.pt": file_digest(directory / f"seed_{seed}.pt"),
    }
    write_record(report_path, report)


def test_method_allows_unsigned_scopes_archive_only(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(archive))
    assert method_allows_unsigned("G_mlp1", archive / "G_mlp1")
    assert method_allows_unsigned("count", archive / "count")
    assert not method_allows_unsigned("count", tmp_path / "output" / "count")
    assert not method_allows_unsigned("H_mlp2", archive / "H_mlp2")
    assert not method_allows_unsigned("G_mean_mlp2", archive / "G_mean_mlp2")

def test_checkpoint_without_weights_fails(tmp_path):
    directory = tmp_path / "H_mlp2"
    _seed_bundle(directory, 0, graph="g", run_signature="r", state_dict=None, with_digests=True)
    validated = validate_seed_bundle(
        directory, 0, graph="g", expected_depth=2, expected_steps=480, legacy=False,
    )
    assert not validated["ok"]
    assert any("state_dict" in issue for issue in validated["issues"])


def test_batch_size_contradiction_on_full_graph_seed(tmp_path):
    directory = tmp_path / "G_mlp2"
    state = TypedEncoder(2, mlp_depth=2).state_dict()
    _seed_bundle(directory, 0, graph="g", run_signature="r", state_dict=state, batch_size=None)
    blob = torch.load(directory / "seed_0.pt", weights_only=True, map_location="cpu")
    blob["batch_size"] = 99
    torch.save(blob, directory / "seed_0.pt")
    _refresh_digests(directory, 0)
    validated = validate_seed_bundle(
        directory, 0, graph="g", expected_depth=2, expected_steps=480,
        expected_batch_size=None, legacy=False,
    )
    assert not validated["ok"]
    assert any("batch_size" in issue for issue in validated["issues"])


def test_step_unit_epoch_on_optimizer_step_run_fails(tmp_path):
    directory = tmp_path / "G_mlp2"
    state = TypedEncoder(2, mlp_depth=2).state_dict()
    _seed_bundle(directory, 0, graph="g", run_signature="r", state_dict=state, step_unit="optimizer_step")
    blob = torch.load(directory / "seed_0.pt", weights_only=True, map_location="cpu")
    blob["step_unit"] = "epoch"
    torch.save(blob, directory / "seed_0.pt")
    _refresh_digests(directory, 0)
    validated = validate_seed_bundle(
        directory, 0, graph="g", expected_depth=2, expected_steps=480,
        expected_step_unit="optimizer_step", legacy=False,
    )
    assert not validated["ok"]
    assert any("step_unit" in issue for issue in validated["issues"])


@pytest.mark.study_archive
@pytest.mark.parametrize("name", SEPTEMBER_NEURAL)
@pytest.mark.parametrize("seed", SEEDS)
def test_all_saved_september_neural_seeds_validate(name, seed):
    directory = method_source_dir(name)
    graph = graph_signature(graph_dir("2026-07-01", 12))
    depth = VERIFIED_DEPTH[name]
    if name == "G_mlp1":
        steps = 780
    elif name == "G_mlp2":
        steps = 480
    else:
        steps = None
    validated = validate_seed_bundle(
        directory,
        seed,
        graph=graph,
        expected_depth=depth,
        expected_steps=steps,
        expected_batch_size=None if name.startswith("G_mlp") else archive_map._UNSET,
        expected_step_unit="optimizer_step" if name.startswith("G_mlp") else archive_map._UNSET,
        legacy=name in ("G_mlp1", "G_mlp2"),
    )
    assert validated["ok"], (name, seed, validated["issues"])


def test_fingerprint_change_invalidates_september_not_october():
    previous = {
        "graph_signature": "g",
        "september_source_fingerprint": {"G_mlp2": "old"},
        "october_source_fingerprint": {"G_mlp2": "ckpt"},
    }
    drop = dependent_keys_for_fingerprint_change(
        previous,
        september_fingerprint={"G_mlp2": "new"},
        october_fingerprint={"G_mlp2": "ckpt"},
        graph="g",
        verify_ok=True,
    )
    assert "subgroup_summary" in drop
    assert "october_depth_transfer" not in drop


def test_verify_records_failure_and_clears_claims(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(archive_map, "OUTPUT_ROOT", tmp_path / "default")
    update_run_manifest(
        {
            "verify_status": "ok",
            "subgroup_summary": "sub.json",
            "october_depth_transfer": True,
            "matched_summary": "m.json",
        },
        path=tmp_path / "run_manifest.json",
    )

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("/missing/seed_4.parquet")

    monkeypatch.setattr(verify_mlp, "_verify_family", boom)
    monkeypatch.setattr(verify_mlp, "graph_signature", lambda *_: "g")
    monkeypatch.setattr(verify_mlp, "holdout_frame", lambda *_: pd.DataFrame({"outcome": []}))
    monkeypatch.setattr(verify_mlp, "load_pool", lambda *_: object())
    monkeypatch.setattr(verify_mlp, "graph_dir", lambda *_: tmp_path)
    with pytest.raises(SystemExit, match="verify-mlp failed"):
        verify_mlp.verify_g_mlp()
    manifest = archive_map.load_run_manifest(tmp_path / "run_manifest.json")
    assert manifest["verify_status"] == "failed"
    assert "subgroup_summary" not in manifest
    assert "october_depth_transfer" not in manifest
    assert "seed_4" in manifest.get("verify_error", "")
    assert (tmp_path / "verify_G_mlp.json").is_file()
    assert not (tmp_path / "default").exists()


def test_load_validated_scores_rejects_stale_graph(tmp_path):
    directory = tmp_path / "G_mlp1"
    state = TypedEncoder(2, mlp_depth=1).state_dict()
    for seed in SEEDS:
        _seed_bundle(directory, seed, graph="g", run_signature="r", state_dict=state, depth=1, steps=780)
    with pytest.raises(ValueError, match="failed artifact validation"):
        archive_map.load_validated_method_scores(
            "G_mlp1", directory, pd.Series(["a", "b"]), graph="stale-graph", require_checkpoint=True,
        )


def test_load_validated_scores_rejects_bad_digest(tmp_path):
    directory = tmp_path / "H_mlp2"
    state = CountMeanHead(mlp_depth=2).state_dict()
    for seed in SEEDS:
        _seed_bundle(directory, seed, graph="g", run_signature="r", state_dict=state, depth=2, steps=100)
    report = json.loads((directory / "seed_0.json").read_text())
    report["artifact_sha256"]["seed_0.parquet"] = "0" * 64
    write_record(directory / "seed_0.json", report)
    with pytest.raises(ValueError, match="failed artifact validation"):
        archive_map.load_validated_method_scores(
            "H_mlp2", directory, pd.Series(["a", "b"]), graph="g", require_checkpoint=True,
        )


def test_unsigned_new_h_rejected_legacy_g_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(tmp_path / "archive"))
    note_ids = pd.Series(["a", "b"])
    legacy = tmp_path / "archive" / "G_mlp2"
    state = TypedEncoder(2, mlp_depth=2).state_dict()
    for seed in SEEDS:
        _seed_bundle(
            legacy, seed, graph="g", run_signature="r", state_dict=state,
            depth=2, steps=480, with_digests=False, step_unit=None,
        )
        report = json.loads((legacy / f"seed_{seed}.json").read_text())
        report.pop("mlp_depth", None)
        write_record(legacy / f"seed_{seed}.json", report)
        blob = torch.load(legacy / f"seed_{seed}.pt", weights_only=True, map_location="cpu")
        blob.pop("mlp_depth", None)
        blob.pop("step_unit", None)
        blob.pop("batch_size", None)
        torch.save(blob, legacy / f"seed_{seed}.pt")

    present = assemble._completed_scores(
        tmp_path, "G_mlp2", "2026-07-01", 12, note_ids,
        graph="g", allow_unsigned=True, directory=legacy,
    )
    assert len(present) == 5

    unsigned_h = tmp_path / "H_mlp2"
    head = CountMeanHead(mlp_depth=2).state_dict()
    for seed in SEEDS:
        _seed_bundle(
            unsigned_h, seed, graph="g", run_signature="r", state_dict=head,
            depth=2, steps=100, with_digests=False,
        )
    with pytest.raises(SystemExit, match="missing artifact digests"):
        assemble._completed_scores(
            tmp_path, "H_mlp2", "2026-07-01", 12, note_ids,
            graph="g", allow_unsigned=True, directory=unsigned_h,
        )


def test_october_interrupted_replacement_clears_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(october, "_data", lambda *args: tmp_path / "data" / args[0] / f"cutoff_{args[1]}")
    monkeypatch.setattr(october, "_published_october_coverage", lambda *_: {"coverage": 1.0})
    monkeypatch.setattr(october, "load_pool", lambda *_: pd.DataFrame({"note_id": ["n0"], "split": ["holdout"]}))
    monkeypatch.setattr(october, "score_baselines", lambda *_: None)
    monkeypatch.setattr(october, "graph_signature", lambda *_: "oct-graph")
    monkeypatch.setattr(
        october,
        "validate_october_outputs",
        lambda *args, **kwargs: {"complete": False, "methods": {}},
    )
    monkeypatch.setattr(
        october,
        "_selected_october_methods",
        lambda manifest, include_h=None: [("G_mlp1", 1, "encoder")],
    )
    for seed in SEEDS:
        _seed_bundle(
            tmp_path / "src", seed, graph="oct-graph", run_signature="r",
            state_dict=TypedEncoder(1).state_dict(), depth=1,
        )

    update_run_manifest(
        {
            "verify_status": "ok",
            "verified_depths": {"G_mlp1": 1},
            "method_map": {"G_mlp1": str(tmp_path / "src")},
            "october_depth_transfer": True,
        },
        path=tmp_path / "run_manifest.json",
    )

    activated = {"n": 0}

    def boom_activate(directory, signature, **kwargs):
        activated["n"] += 1
        activate_run(directory, signature, **kwargs)
        raise RuntimeError("interrupted after activate")

    monkeypatch.setattr(october, "activate_run", boom_activate)

    def fake_load(_dir):
        from torch_geometric.data import HeteroData

        data = HeteroData()
        data["rater"].num_nodes = 1
        data["note"].num_nodes = 1
        data["note"].x = torch.zeros(1, 2)
        return data, ["n0"], pd.DataFrame({"note_id": ["n0"]})

    monkeypatch.setattr(october, "_load", fake_load)
    monkeypatch.setattr(
        october,
        "_prepare",
        lambda *args, **kwargs: (None, torch.zeros(1), torch.zeros(1), None, None),
    )
    for window in ("2026-07-01", "2026-10-01"):
        path = tmp_path / "data" / window / "cutoff_12"
        path.mkdir(parents=True)
        pd.DataFrame({"rater_id": ["r0", "__sentinel__"]}).to_parquet(path / "rater_id_map.parquet")

    with pytest.raises(RuntimeError, match="interrupted after activate"):
        october.score_october_from_manifest(include_h=False)

    manifest = archive_map.load_run_manifest(tmp_path / "run_manifest.json")
    assert manifest.get("october_depth_transfer") is False
    assert activated["n"] == 1


def test_october_missing_h_seed_blocks_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    update_run_manifest(
        {
            "verify_status": "ok",
            "verified_depths": {"G_mlp1": 1, "G_mlp2": 2, "H_mlp2": 2},
            "method_map": {
                "G_mlp1": str(tmp_path / "G_mlp1"),
                "G_mlp2": str(tmp_path / "G_mlp2"),
                "H_mlp2": str(tmp_path / "H_mlp2"),
            },
        },
        path=tmp_path / "run_manifest.json",
    )
    state = TypedEncoder(2, mlp_depth=1).state_dict()
    for name, depth, steps in (("G_mlp1", 1, 780), ("G_mlp2", 2, 480)):
        for seed in SEEDS:
            _seed_bundle(
                tmp_path / name, seed, graph="g", run_signature="r",
                state_dict=TypedEncoder(2, mlp_depth=depth).state_dict(),
                depth=depth, steps=steps,
            )
    head = CountMeanHead(mlp_depth=2).state_dict()
    for seed in range(4):
        _seed_bundle(tmp_path / "H_mlp2", seed, graph="g", run_signature="r", state_dict=head, depth=2, steps=100)

    with pytest.raises(SystemExit, match="selected October source incomplete"):
        october.score_october_from_manifest(include_h=True)
    manifest = archive_map.load_run_manifest(tmp_path / "run_manifest.json")
    assert manifest.get("october_depth_transfer") is False


def test_october_g_only_selection():
    manifest = {
        "verified_depths": {"G_mlp1": 1, "G_mlp2": 2, "H_mlp2": 2},
        "october_selected_methods": ["G_mlp1", "G_mlp2"],
    }
    selected = october._selected_october_methods(manifest, include_h=True)
    assert [name for name, _, _ in selected] == ["G_mlp1", "G_mlp2"]
    selected_default = october._selected_october_methods(
        {"verified_depths": {"G_mlp1": 1, "G_mlp2": 2, "H_mlp2": 2}},
        include_h=False,
    )
    assert [name for name, _, _ in selected_default] == ["G_mlp1", "G_mlp2"]


def test_signed_fingerprints_use_current_files_and_active_generation(tmp_path):
    directory = tmp_path / "H_mlp2"
    _seed_bundle(directory, 0, graph="g", run_signature="a", state_dict=CountMeanHead(2).state_dict())
    checkpoint = directory / "seed_0.pt"
    scores = directory / "seed_0.parquet"
    original = scores.read_bytes()
    scored = archive_map.method_score_fingerprint(directory, "H_mlp2")
    fitted = archive_map.method_checkpoint_fingerprint(directory)

    _write_parquet(scores, scores=(0.4, 0.5))
    assert archive_map.method_score_fingerprint(directory, "H_mlp2") != scored
    assert archive_map.method_checkpoint_fingerprint(directory) == fitted
    scores.write_bytes(original)
    activate_run(directory, "b")
    assert archive_map.method_score_fingerprint(directory, "H_mlp2") != scored
    assert archive_map.method_checkpoint_fingerprint(directory) != fitted
    replacement = archive_map.method_checkpoint_fingerprint(directory)
    checkpoint.unlink()
    assert archive_map.method_checkpoint_fingerprint(directory) != replacement


def test_partial_scoring_head_is_invalid(tmp_path):
    directory = tmp_path / "H_mlp2"
    _seed_bundle(directory, 0, graph="g", run_signature="a", state_dict={"mlp.4.weight": torch.ones(1, 16)})
    validated = validate_seed_bundle(directory, 0, graph="g", expected_depth=2)
    assert not validated["ok"]
    assert any("linear layers" in issue for issue in validated["issues"])


def test_load_scores_holds_one_lock_for_entire_method(tmp_path, monkeypatch):
    from contextlib import contextmanager

    directory = tmp_path / "H_mlp2"
    state = CountMeanHead(2).state_dict()
    for seed in SEEDS:
        _seed_bundle(directory, seed, graph="g", run_signature="a", state_dict=state)
    real_lock = archive_map.artifact_lock
    real_reader = archive_map.load_aligned_scores
    reads = []

    @contextmanager
    def trace_lock(path, *, shared):
        assert path == directory and shared
        with real_lock(path, shared=shared):
            yield
        assert len(reads) == len(SEEDS)

    def read(*args, **kwargs):
        reads.append(args[0].name)
        return real_reader(*args, **kwargs)

    monkeypatch.setattr(archive_map, "artifact_lock", trace_lock)
    monkeypatch.setattr(archive_map, "load_aligned_scores", read)
    result = archive_map.load_validated_method_scores("H_mlp2", directory, pd.Series(["a", "b"]), graph="g")
    assert list(result) == list(SEEDS)


def test_report_cannot_republish_after_failed_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "output"))
    update_run_manifest({"verify_status": "ok"})
    check = archive_map.prepare_report({}, (), tmp_path, "g", report_keys=("subgroup_summary",))
    update_run_manifest({"verify_status": "failed"}, clear_dependents_if=True)
    with pytest.raises(SystemExit, match="verification failed"):
        check()
    assert "subgroup_summary" not in archive_map.load_run_manifest()


def test_october_repairs_summary_and_baseline_from_saved_generation(tmp_path, monkeypatch):
    from community_notes_early_graph_triage.study.artifacts import publish_scored_result

    notes = pd.Series(["a", "b"])
    active_dir = tmp_path / "G_mlp2"
    activate_run(active_dir, "saved")

    def baseline(name):
        destination = tmp_path / name
        publish_scored_result(
            destination / "metrics.json", {"at_frac": {"0.01": {"recall": 0.5}}},
            notes, [0.1, 0.2], graph="g", score_path=destination / "scores.parquet",
        )

    baseline("count")
    baseline("mean")

    def repair(window, cutoff, *, out, methods):
        assert (window, cutoff, out, methods) == ("2026-10-01", 12, tmp_path, ("newest",))
        baseline("newest")

    monkeypatch.setattr(october, "score_baselines", repair)
    validated = {"methods": {"G_mlp2": {
        "run_signature": "saved", "seeds": [{"recall": 0.25} for _ in SEEDS],
    }}}
    october._finish_october_reports(tmp_path, validated, [("G_mlp2", 2, "encoder")], {}, notes, "g")
    assert json.loads((active_dir / "summary.json").read_text())["mean"] == 0.25
    assert (tmp_path / "newest" / "metrics.json").is_file()


def test_ablation_manifest_is_published_only_after_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from community_notes_early_graph_triage.study import depth2_ablations
    from community_notes_early_graph_triage.study.fit import _Attempt

    root = tmp_path / "output"
    data = tmp_path / "graph"
    data.mkdir()
    (data / "hetero_graph.pt").touch()
    monkeypatch.setenv("RESULTS_ROOT", str(root))
    model = CountMeanHead(2).state_dict()
    graph = {"rater": SimpleNamespace(num_nodes=1)}
    monkeypatch.setattr(depth2_ablations, "graph_dir", lambda *_: data)
    monkeypatch.setattr(depth2_ablations, "load_cutoff", lambda *_: (graph, [], None))
    monkeypatch.setattr(depth2_ablations, "graph_signature", lambda *_: "g")
    monkeypatch.setattr(depth2_ablations, "loss_tensors", lambda *_a, **_k: ([0], None))
    monkeypatch.setattr(depth2_ablations, "fit_steps", lambda *_a, **_k: {"dev_loss": [], "state_dict": model})
    monkeypatch.setattr(depth2_ablations, "best_step", lambda *_: (0.1, 1))
    monkeypatch.setattr(depth2_ablations, "cutoff_source", lambda *_: None)
    fake_report = {"holdout": {"at_frac": {"0.01": {"recall": 0.25}}}}

    def score(_fitted, _boundary, path):
        write_record(path, fake_report)
        return fake_report

    def interrupt(_root, _choose, _batch, run, **_):
        attempt = _Attempt(tmp_path / "stage", False, root)
        run(None, attempt)
        assert not (root / "run_manifest.json").exists()
        raise RuntimeError("interrupted before publication")

    monkeypatch.setattr(depth2_ablations, "score_holdout", score)
    monkeypatch.setattr(depth2_ablations, "retry_family", interrupt)
    with pytest.raises(RuntimeError, match="interrupted before publication"):
        depth2_ablations.run_depth2_ablations()
    assert not (root / "run_manifest.json").exists()

    def complete(_root, _choose, _batch, run, **_):
        attempt = _Attempt(tmp_path / "stage", False, root)
        run(None, attempt)
        attempt.publish()

    monkeypatch.setattr(depth2_ablations, "retry_family", complete)
    depth2_ablations.run_depth2_ablations()
    manifest = archive_map.load_run_manifest()
    assert manifest["verified_depths"] == {"H_mlp2": 2, "C_mlp2": 2, "G_mean_mlp2": 2}
    assert (root / "selection_depth2_ablations.json").is_file()
