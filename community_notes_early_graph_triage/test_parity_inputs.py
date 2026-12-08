import pytest

from scripts.check_parity import compare


def test_compare_rejects_missing_and_empty_captures(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        compare(tmp_path / "left", tmp_path / "right")
    with pytest.raises(ValueError, match="has no artifacts"):
        compare(tmp_path, tmp_path)


def test_compare_ignores_run_signatures_but_checks_graph_identity(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    (before / "seed.json").write_text('{"run_signature": "old code", "graph_signature": "same graph", "score": 0.1}')
    report = after / "seed.json"
    report.write_text('{"run_signature": "new code", "graph_signature": "same graph", "score": 0.1}')
    compare(before, after)
    report.write_text('{"run_signature": "new code", "graph_signature": "changed graph", "score": 0.1}')
    with pytest.raises(AssertionError, match="parity mismatch in seed.json"):
        compare(before, after)
