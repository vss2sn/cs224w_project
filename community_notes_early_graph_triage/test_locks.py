"""Frozen dates, directories, and the August step picker.

The integers are UTC midnights from ``pd.Timestamp``.
"""

from __future__ import annotations

import pytest

FROZEN_MS = {
    "2026-01-01": 1767225600000,
    "2026-02-01": 1769904000000,
    "2026-03-01": 1772323200000,
    "2026-04-01": 1775001600000,
    "2026-05-01": 1777593600000,
    "2026-06-01": 1780272000000,
    "2026-07-01": 1782864000000,
    "2026-08-01": 1785542400000,
    "2026-09-01": 1788220800000,
    "2026-10-01": 1790812800000,
    "2026-12-05": 1796428800000,
}


def test_millisecond_helpers_match_frozen_utc_midnights():
    import pandas as pd

    from community_notes_early_graph_triage.config import PRIMARY
    from community_notes_early_graph_triage.paths import ms
    from community_notes_early_graph_triage.study.primary import _ms as primary_ms
    from community_notes_early_graph_triage.study.neural_runs import _ms as queue_ms

    bounds = PRIMARY.bounds_ms()
    for day, millis in FROZEN_MS.items():
        stamp = int(pd.Timestamp(day, tz="UTC").value // 10**6)
        assert stamp == millis
        assert ms(day) == millis
        assert primary_ms(day) == millis
        assert queue_ms(day) == millis
    assert bounds["select_start"] == FROZEN_MS["2026-07-01"]
    assert bounds["select_end"] == FROZEN_MS["2026-08-01"]
    assert bounds["refit_start"] == FROZEN_MS["2026-07-01"]
    assert bounds["refit_end"] == FROZEN_MS["2026-09-01"]
    assert bounds["score_start"] == FROZEN_MS["2026-09-01"]
    assert bounds["score_end"] == FROZEN_MS["2026-10-01"]


def test_window_directories_follow_the_december_layout(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    from community_notes_early_graph_triage.config import data_root, results_root
    from community_notes_early_graph_triage.study.baseline_runs import _data, _out

    assert _data("2026-07-01", 12) == (
        data_root() / "communitynotes" / "2026-12-05" / "2026-07-01" / "cutoff_12"
    )
    assert _out("2026-07-01", 12) == results_root() / "2026-07-01" / "cutoff_12"
    assert _data("2026-04-01", 6) == (
        data_root() / "communitynotes" / "2026-12-05" / "2026-04-01" / "cutoff_6"
    )
    assert _out("2026-04-01", 6) == results_root() / "2026-04-01" / "cutoff_6"


def test_best_step_picks_the_lower_mean_and_the_earlier_tie():
    from community_notes_early_graph_triage.study.fit import best_step

    lower_at_40 = [
        [{"step": 20, "loss": 0.5}, {"step": 40, "loss": 0.2}],
        [{"step": 20, "loss": 0.5}, {"step": 40, "loss": 0.4}],
    ]
    loss, step = best_step(lower_at_40)
    assert step == 40
    assert loss == pytest.approx(0.3)
    tied = [
        [{"step": 20, "loss": 0.5}, {"step": 40, "loss": 0.4}],
        [{"step": 20, "loss": 0.3}, {"step": 40, "loss": 0.4}],
    ]
    assert best_step(tied) == (0.4, 20)


def test_best_step_rejects_a_missing_step():
    from community_notes_early_graph_triage.study.fit import best_step

    histories = [
        [{"step": 20, "loss": 0.5}, {"step": 40, "loss": 0.4}],
        [{"step": 40, "loss": 0.4}],
    ]
    with pytest.raises(SystemExit, match="step 20"):
        best_step(histories)


@pytest.mark.parametrize("later_steps", [[20, 40], [20, 20], []])
def test_best_step_rejects_extra_duplicate_or_empty_later_seed(later_steps):
    from community_notes_early_graph_triage.study.fit import best_step

    histories = [
        [{"step": 20, "loss": 0.5}],
        [{"step": step, "loss": 0.4} for step in later_steps],
    ]
    with pytest.raises(SystemExit, match="seed histories disagree"):
        best_step(histories)
