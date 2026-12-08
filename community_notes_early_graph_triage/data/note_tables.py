"""Legacy note-table writer.

December windows are built by ``build_windows``. This entry point no longer
writes ``pool_12h.parquet``.
"""

from __future__ import annotations


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
