import sys

import pytest

from community_notes_early_graph_triage import assemble
from community_notes_early_graph_triage.report import camps


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], [{}]),
        (
            ["all"],
            [
                {"window": "2026-01-01", "dev_start": "2026-02-01", "dev_end": "2026-03-01"},
                {"window": "2026-04-01", "dev_start": "2026-05-01", "dev_end": "2026-06-01"},
                {},
                {"window": "2026-10-01", "dev_start": None, "dev_end": None, "factor_window": "2026-07-01"},
            ],
        ),
    ],
)
def test_assemble_camp_cli_dispatch(monkeypatch, args, expected):
    seen = []
    monkeypatch.setattr(camps, "camps", lambda **kwargs: seen.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["assemble", "camps", *args])
    assemble.main()
    assert seen == expected


def test_assemble_camp_cli_rejects_unknown_selector(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["assemble", "camps", "typo"])
    with pytest.raises(SystemExit, match=r"usage: assemble camps \[all\]"):
        assemble.main()


def test_assemble_accepts_explicit_historical_mode(monkeypatch):
    seen = []
    monkeypatch.setattr(camps, "camps", lambda **kwargs: seen.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["assemble", "camps", "--allow-unsigned"])
    assemble.main()
    assert seen == [{"allow_unsigned": True}]
