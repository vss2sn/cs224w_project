import sys

import pytest

from community_notes_early_graph_triage.study import feature_heads, run_queue

MONTHS = [
    ("2026-04-01", "2026-05-01", "2026-05-01", "2026-06-01", "2026-06-01", "2026-06-01"),
    ("2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01", "2026-03-01"),
]


@pytest.mark.parametrize(("command", "expected"), [
    (None, [("score_baselines", ("2026-07-01", 12), {})]),
    ("baselines", [("score_baselines", ("2026-07-01", 12), {})]),
    ("factors", [("run_factors", ("2026-07-01", 12, "2026-09-01"), {"extras": True})]),
    ("relational", [("run_relational", (), {})]),
    ("mlp-depth", [("run_typed_mlp_depth", (), {})]),
    ("mlp-lr-sensitivity", [("run_mlp_lr_sensitivity", (), {})]),
    ("cutoffs", [("run_cutoff_refits", (), {})]),
    ("cutoff-neural", [("run_cutoff_refits", (), {"with_factors": False})]),
    ("months", [("run_month", args, {}) for args in MONTHS]),
    ("months-neural", [("run_month", args, {"with_factors": False}) for args in MONTHS]),
    ("october-graph", [("remap_october", (), {})]),
    ("october", [("transfer_october_factors", (), {}), ("score_october", (), {})]),
    ("october-factors", [("transfer_october_factors", (), {})]),
    ("heads", [("run_heads", (), {})]),
    ("features", [("build_primary_features", (), {})]),
    ("summarize", [("summarize_primary", (), {})]),
    ("strata", [("fill_saved_score_bins", (), {})]),
])
def test_queue_cli_dispatch_keeps_the_study_order(monkeypatch, command, expected):
    seen = []

    def recorder(name):
        def invoke(*args, **kwargs):
            seen.append((name, args, kwargs))
            return 0
        return invoke

    for name in {name for name, _, _ in expected}:
        owner = run_queue if hasattr(run_queue, name) else feature_heads
        monkeypatch.setattr(owner, name, recorder(name))
    monkeypatch.setattr(sys, "argv", ["run_queue"] if command is None else ["run_queue", command])
    run_queue.main()
    assert seen == expected


def test_queue_cli_verify_mlp(monkeypatch):
    seen = []

    def fake_verify():
        seen.append("verify_g_mlp")
        return {"status": "ok"}

    import community_notes_early_graph_triage.study.verify_mlp as verify_mlp

    monkeypatch.setattr(verify_mlp, "verify_g_mlp", fake_verify)
    monkeypatch.setattr(sys, "argv", ["run_queue", "verify-mlp"])
    # Import path used inside run_queue.main
    monkeypatch.setitem(
        sys.modules,
        "community_notes_early_graph_triage.study.verify_mlp",
        verify_mlp,
    )
    run_queue.main()
    assert seen == ["verify_g_mlp"]


def test_queue_cli_rejects_an_unknown_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_queue", "unknown"])
    with pytest.raises(SystemExit, match="unknown command unknown"):
        run_queue.main()


def test_queue_cli_rejects_unused_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_queue", "baselines", "2026-10-01"])
    with pytest.raises(SystemExit, match="unexpected arguments"):
        run_queue.main()
