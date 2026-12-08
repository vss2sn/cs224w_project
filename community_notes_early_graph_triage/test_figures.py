"""Regression tests for standalone figure generation and its input paths."""

import shutil
from pathlib import Path

import pytest

from community_notes_early_graph_triage import config, figures
from community_notes_early_graph_triage.paths import graph_dir, result_dir


@pytest.fixture
def clone(tmp_path, monkeypatch):
    root = tmp_path / "clone"
    root.mkdir()
    monkeypatch.setattr(config, "CODE_ROOT", root)
    monkeypatch.delenv("DATA_ROOT", raising=False)
    monkeypatch.delenv("RESULTS_ROOT", raising=False)
    return root


def test_standalone_figures_use_bundled_results(clone, capsys):
    bundled = clone / "report" / "results"
    source = Path(__file__).resolve().parents[1] / "report" / "results"
    shutil.copytree(source, bundled)
    published = clone / "report" / "figures" / "pipeline.png"
    published.parent.mkdir()
    published.write_bytes(b"published figure")

    figures.main()

    out = clone / "figures"
    assert {file.name for file in out.iterdir()} == {
        "pipeline.png", "pqr.png", "cutoffs.png", "months.png", "camps.png", "budget.png",
    }
    for png in out.iterdir():
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not (clone.parent / "final").exists()
    assert published.read_bytes() == b"published figure"
    assert figures._report_results_root() == bundled
    assert result_dir("2026-07-01", 12) == clone / "results" / "2026-07-01" / "cutoff_12"
    output = capsys.readouterr().out
    assert "signed raters skipped; missing inputs:" in output
    assert "hetero_graph.pt" in output
    assert "rater_id_map.parquet" in output
    assert "seed_0_factors.npz" in output


def test_live_results_and_explicit_override_take_precedence(clone, monkeypatch):
    (clone / "report" / "results").mkdir(parents=True)
    live = clone / "results"
    live.mkdir()
    assert figures._report_results_root() == live

    override = clone / "missing-override"
    monkeypatch.setenv("RESULTS_ROOT", str(override))
    assert figures._report_results_root() == override
    assert config.results_root() == override


def test_course_layout_preserves_figure_output(clone, monkeypatch):
    project = clone / "project"
    code = project / "code"
    code.mkdir(parents=True)
    final = project / "final"
    (final / "results").mkdir(parents=True)
    (code / "report" / "results").mkdir(parents=True)
    monkeypatch.setattr(config, "CODE_ROOT", code)

    assert figures._output_dir() == final / "figures"
    assert figures._report_results_root() == final / "results"


@pytest.mark.parametrize("missing", ["hetero_graph.pt", "rater_id_map.parquet", "seed_0_factors.npz"])
def test_signed_raters_skips_if_any_input_is_missing(clone, capsys, missing):
    graph = graph_dir("2026-07-01", 12)
    factors = result_dir("2026-07-01", 12) / "rank2"
    inputs = [graph / "hetero_graph.pt", graph / "rater_id_map.parquet", factors / "seed_0_factors.npz"]
    for path in inputs:
        if path.name != missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    bundled_factors = clone / "report" / "results" / factors.relative_to(config.results_root())
    bundled_factors.mkdir(parents=True)
    (bundled_factors / "seed_0_factors.npz").touch()
    json_path, png_path = clone / "signed_raters.json", clone / "signed_raters.png"

    figures.signed_raters(json_path, png_path)

    missing_path = next(path for path in inputs if path.name == missing)
    assert capsys.readouterr().out.rstrip() == f"signed raters skipped; missing inputs: {missing_path}"
    assert not json_path.exists()
    assert not png_path.exists()


def test_recall_ignores_stale_aggregates_for_runs_marked_not_run():
    summary = {"mean": 0.5, "min": 0.4, "max": 0.6}
    assert figures._recall(summary) == (0.5, 0.4, 0.6)
    assert figures._recall({**summary, "status": "not run"}) is None
