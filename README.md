# Early-graph triage for Community Notes

At a cutoff, some notes are still Needs More Ratings. This repository ranks which of those notes the next raters should see. Publication stays with X's scorer. A positive label is the snapshot status `CURRENTLY_RATED_HELPFUL`. Recall@K is the share of notes with that snapshot status, not a measure of usefulness to readers.

The primary cutoff is 12 hours after note creation. Training uses notes created in July and August 2026. September 2026 is the scored queue. October, March, and June are later checks. The snapshot is the public Community Notes release of 5 December 2026. The observation edge is the newest note-creation time in that file, `2026-12-03T04:46:59.975Z`.

A short reading of the September ranking, the label, notes later withdrawn, and why the replay is not the criterion is in [`ai_summary_of_results.md`](ai_summary_of_results.md). The JSON files under `report/results/` are the source for the counts in that note.

## Setup

```bash
cd project/code
python -m pip install -e .
```

`DATA_ROOT` is the directory that contains `communitynotes/`. `RESULTS_ROOT` is where summaries are written. A clone of this repository does not need the parent course checkout. Point the two variables at directories you choose. The synthetic smoke command works with an empty data directory.

## Tests

Default suite, which skips the relational propagation contract:

```bash
python -m pytest -q
```

The contract, which passed before the relational encoder was scored:

```bash
python -m pytest -o addopts= -m relational_contract
```

## Synthetic smoke

This command does not download the snapshot and does not read Drive. It fits a tiny typed encoder on synthetic notes and writes a summary under `RESULTS_ROOT`.

```bash
python -m community_notes_early_graph_triage.smoke
```

## Full study

These commands read the 5 December extract. They write under `RESULTS_ROOT`. A family that exceeds about ten times the reference timing records a stop in `timing.json` and does not start later seeds of that family.

```bash
python -m community_notes_early_graph_triage.build_windows
python -m community_notes_early_graph_triage.primary
python -m community_notes_early_graph_triage.run_queue factors
python -m community_notes_early_graph_triage.run_queue relational
python -m community_notes_early_graph_triage.run_queue cutoff-neural
python -m community_notes_early_graph_triage.run_queue cutoffs
python -m community_notes_early_graph_triage.run_queue months-neural
python -m community_notes_early_graph_triage.run_queue months
python -m community_notes_early_graph_triage.run_queue october
python -m community_notes_early_graph_triage.run_queue heads
python -m community_notes_early_graph_triage.assemble matched
python -m community_notes_early_graph_triage.assemble dropped
python -m community_notes_early_graph_triage.assemble replay
python -m community_notes_early_graph_triage.assemble camps
python -m community_notes_early_graph_triage.figures
```

`cutoff-neural` and `months-neural` refit the encoders only. `cutoffs` and `months` repeat those neural refits and also fit rank 1 and rank 2 for the other cutoffs and for March and June.

`python -m community_notes_early_graph_triage.archive` is the stream that published the 48-hour ratings parquet. The published run already passed the clock gate. Summaries, figures, and provenance files from that run are copied under `report/` so a clone can read them without the raw archive.

## Report

- [`ai_summary_of_results.md`](ai_summary_of_results.md) is a short reading of those results for a reviewer.
- `report/results/` holds each `summary.json`, the deterministic `metrics.json` files, the camp, matched, dropped, and replay summaries, `selection.json`, `selection_R.json`, `snapshot.json`, and `shards.json`.
- `report/figures/` holds the pipeline, the five-rater P/Q/R sketch, the signed-rater sample, the budget plot, the camp chart, the cutoff curves, and the month bars.

Recall@K in those files is a snapshot status. A stochastic range is five runs, seeds 0–4. The milestone directory and the 8 November extract are not inputs to these commands.
