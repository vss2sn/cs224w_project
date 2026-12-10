"""Command dispatcher for the December study."""

from __future__ import annotations

import sys

from community_notes_early_graph_triage.study.baseline_runs import fill_saved_score_bins, score_baselines
from community_notes_early_graph_triage.study.factor_runs import run_factors
from community_notes_early_graph_triage.study.mlp_depth import run_typed_mlp_depth
from community_notes_early_graph_triage.study.mlp_lr_sensitivity import run_mlp_lr_sensitivity
from community_notes_early_graph_triage.study.neural_runs import run_cutoff_refits, run_month, run_relational
from community_notes_early_graph_triage.study.october import remap_october, score_october


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    args = sys.argv[2:]
    if args and (command not in ("summarize", "strata") or args != ["--allow-unsigned"]):
        raise SystemExit(f"unexpected arguments for run_queue {command}: {' '.join(args)}")
    options = {"allow_unsigned": True} if args else {}
    if command == "baselines":
        score_baselines("2026-07-01", 12)
    elif command == "factors":
        run_factors("2026-07-01", 12, "2026-09-01", extras=True)
    elif command == "relational":
        run_relational()
    elif command == "mlp-depth":
        run_typed_mlp_depth()
    elif command == "mlp-lr-sensitivity":
        run_mlp_lr_sensitivity()
    elif command == "cutoffs":
        run_cutoff_refits()
    elif command == "cutoff-neural":
        run_cutoff_refits(with_factors=False)
    elif command == "months":
        run_month("2026-04-01", "2026-05-01", "2026-05-01", "2026-06-01", "2026-06-01", "2026-06-01")
        run_month("2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01", "2026-03-01")
    elif command == "months-neural":
        run_month("2026-04-01", "2026-05-01", "2026-05-01", "2026-06-01", "2026-06-01", "2026-06-01", with_factors=False)
        run_month("2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01", "2026-03-01", with_factors=False)
    elif command == "october-graph":
        remap_october()
    elif command == "october":
        from community_notes_early_graph_triage.study.feature_heads import transfer_october_factors

        transfer_october_factors()
        score_october()
    elif command == "october-factors":
        from community_notes_early_graph_triage.study.feature_heads import transfer_october_factors

        transfer_october_factors()
    elif command == "heads":
        from community_notes_early_graph_triage.study.feature_heads import run_heads

        run_heads()
    elif command == "features":
        from community_notes_early_graph_triage.study.feature_heads import build_primary_features

        build_primary_features()
    elif command == "summarize":
        from community_notes_early_graph_triage.study.feature_heads import summarize_primary

        summarize_primary(**options)
    elif command == "strata":
        print(f"updated {fill_saved_score_bins(**options)}", flush=True)
    else:
        raise SystemExit(f"unknown command {command}")


if __name__ == "__main__":
    main()
