# Early-graph triage for Community Notes

This project ranks unresolved Community Notes for contributor review using the ratings available 12 hours after each note was written. A note enters the queue if it has no recorded exit from Needs More Ratings by the cutoff. X's Community Notes scoring system assigns official statuses. Recall@K is the fraction of the queue’s snapshot-Helpful notes (December status `CURRENTLY_RATED_HELPFUL`) that appear in its first K review slots.

The primary comparison uses July 2026 for training, August for selecting the number of training steps, and July and August together for the final fit. September and October use those same frozen weights. March and June use separate fits. A follow-up compares July–September and March–September training windows on the October and November queues. All evaluations use outcomes from the 5 December 2026 snapshot. The latest note-creation time in that file is `2026-12-03T04:46:59.975Z`.

At a 1% review budget, the graph model (G₂) retrieved more snapshot-Helpful notes on average than the count-and-mean model (H₂) in both September and October. H₂ led at 5% and 10% in both months. Measuring whether these rankings help notes reach Helpful sooner would require a live test.

## Reproduce the September 1% shortlist

From the code repository root (`project/code` in the course checkout), run this with Python 3.11 or newer. It needs only the standard library and the [bundled per-run counts](report/depth2/september-subgroup.json).

```bash
python3 scripts/quick_start.py
```

At hour 12, the September queue had 102,229 notes, including 3,305 snapshot-Helpful notes. In 1,022 review slots, G2 captured 230.6 expected Helpful notes (6.98% recall), H2 captured 205.9 (6.23%), and newest-first captured 33.0 (1.00%). The command averages the five trained runs after tied scores receive fractional credit. Newest-first has one deterministic result.

The [companion analyses](report/followups/README.md) include scripts and saved results for exact vote-mix matching, historical timing, shortlists for sparsely rated notes, frozen-weight transfer, and experiments on training history and unseen raters. The [October and November reproduction instructions](report/followups/README.md#reproduce-the-october-and-november-training-window-comparison) list the inputs, commands, and fields containing the paired differences. To train an encoder on synthetic data, see [Synthetic smoke](#synthetic-smoke).

## Setup

Run from the root of this repository (`project/code` in the course checkout). Use Python 3.11 or newer. The editable install includes PyTorch, PyTorch Geometric (PyG), and the plotting dependencies.

```bash
python -m pip install -e '.[dev]'
```

- `DATA_ROOT` is the directory containing `communitynotes/`. The full study reads `communitynotes/2026-12-05/` under it. The default is `project/data/` in the course checkout when that directory exists, or `data/` in a standalone clone.
- `RESULTS_ROOT` holds new results, organized by window and cutoff under `<window>/cutoff_<hours>/`. The default is `project/final/results/` in the course checkout when `project/final/` exists, or `results/` in a standalone clone. Use a fresh results directory when comparing revisions so cached seeds and selections don't mask changes.
- `report/` contains the bundled figures, results, and input manifests. The main study writes runs under `RESULTS_ROOT`. The follow-up scripts write regenerated monthly JSON reports beside the scripts in `report/followups/`.

## Tests

The default suite runs without a downloaded study archive.

```bash
python -m pytest -q
```

Run the PyG propagation contract and the saved-study verification separately:

```bash
python -m pytest -o addopts= -m relational_contract
ARCHIVE_RESULTS_ROOT=/absolute/path/to/results RESULTS_ROOT=/absolute/path/to/results_next \
  python -m pytest -o addopts= -m study_archive
```

The second command also needs the December cutoff data under `DATA_ROOT`.

## Synthetic smoke

This command needs no dataset or downloads. It fits a tiny encoder and writes artifacts under `RESULTS_ROOT/smoke/`.

```bash
RESULTS_ROOT="$(mktemp -d)" python -m community_notes_early_graph_triage.smoke
```

## Full study

Place `noteStatusHistory-00000.zip` and `ratings_pre_cutoff_48h.parquet` in the December snapshot directory. If you have the status archive but need to reconstruct the ratings parquet, run `python -m community_notes_early_graph_triage.archive` first. The rebuild checks the cumulative clock error rate before publishing. The original release passed the historical early-sample check; its final clock counts are not included in the published bundle.

The commands below write new study results. When a fit exceeds its timing limit, the runner records the stop in `timing.json` and does not start later seeds of that family in that invocation.

```bash
python -m community_notes_early_graph_triage.build_windows 2026-07-01 2026-01-01 2026-04-01 2026-10-01
python -m community_notes_early_graph_triage.primary
python -m community_notes_early_graph_triage.run_queue baselines
python -m community_notes_early_graph_triage.run_queue factors
python -m community_notes_early_graph_triage.run_queue relational
python -m community_notes_early_graph_triage.run_queue mlp-depth
python -m community_notes_early_graph_triage.run_queue mlp-lr-sensitivity
python -m community_notes_early_graph_triage.run_queue cutoffs
python -m community_notes_early_graph_triage.run_queue months
python -m community_notes_early_graph_triage.run_queue october
python -m community_notes_early_graph_triage.run_queue heads
python -m community_notes_early_graph_triage.run_queue summarize
python -m community_notes_early_graph_triage.assemble matched
python -m community_notes_early_graph_triage.assemble dropped
python -m community_notes_early_graph_triage.assemble replay
python -m community_notes_early_graph_triage.assemble camps all
python -m community_notes_early_graph_triage.figures
```

`cutoff-neural` and `months-neural` skip the factor fits but still include the deterministic baselines. The default `build_windows` command builds only the July window. `run_queue strata` backfills rating-count metrics in existing reports from saved scores without refitting. Report assembly reads saved individual scores or factors; the bundled summary JSON files alone are not sufficient.

`assemble camps` without a window still regenerates September only. `run_queue mlp-depth` selects August steps for TypedEncoder MLP depths 1/2/3/5/10 with a 7600-step full-graph cap, then refits and scores each `G_mlp*` family on September; it does not overwrite primary `G/`. `run_queue mlp-lr-sensitivity` is a deep-MLP learning-rate sensitivity probe for depths 5 and 10 at Adam 3e-4 and 1e-4 under the same selection protocol. `run_queue summarize` regenerates the primary QS-MF and ordinal summaries.

Run `build_windows` after changing the status or rating archive. A fresh `RESULTS_ROOT` does not rebuild cutoff graphs. A completed cutoff needs the graph, note pool, window-note table and ordered ID maps. New cutoffs record their input and output hashes and are reused only when those match. A completed scored seed also needs its JSON report, score parquet, and any checkpoint or fitted parameters. Report assembly checks the graph and required source fits. To use original unsigned artifacts, pass `--allow-unsigned` after an assembly command, `run_queue summarize`, or `run_queue strata`. Use that option with the matching historical graphs and scores, since a missing signature leaves their association unverified. A pending October rater remap can be finished with `run_queue october-graph` against the same `DATA_ROOT`, regardless of results directory.

If a later CUDA out-of-memory error interrupts selection or refitting, the affected family discards that attempt and starts again at a smaller fixed neighborhood batch. Inference can reduce its batch independently without changing the fit. Cutoff and extra-head refits inherit a frozen schedule: if that training schedule cannot fit, the affected method is marked `not run` instead of silently switching from steps to epochs.

`step_unit` identifies whether `frozen_steps` counts full-graph optimizer steps or neighborhood-batch epochs. `ageG` refits a separate model at each cutoff and supplies the same age to every note in that fit. Its extra input changes the first layer's effective bias and its training parameterization.

## Reproduce the selected depth-2 reports

The [compact depth-2 bundle](report/depth2/README.md) contains the study results used in the draft. To regenerate those tables from individual scores, set `DATA_ROOT` to the prepared December cutoff data and choose separate input and output roots:

```bash
export ARCHIVE_RESULTS_ROOT=/absolute/path/to/results
export RESULTS_ROOT=/absolute/path/to/results_next
python -m community_notes_early_graph_triage.run_queue verify-mlp
python -m community_notes_early_graph_triage.run_queue matched-mapped
python -m community_notes_early_graph_triage.run_queue dropped-mapped
python -m community_notes_early_graph_triage.run_queue seed-overlap
python -m community_notes_early_graph_triage.run_queue subgroup
python -m community_notes_early_graph_triage.run_queue rater-coverage
python -m community_notes_early_graph_triage.run_queue october-depth
```

`rater-coverage` also reads the December status archive under `DATA_ROOT`. It compares saved depth-2 scores within the sparse queue by how many early ratings came from trained raters, then breaks down the full-queue gain by historical time to Helpful.

The archive contains the saved September depth study and baselines. The output root must already hold the saved depth-2 ablation bundles to regenerate the complete September tables. If you intend to train fresh ablations, run `depth2-ablations` before `verify-mlp`. October uses the prepared remapped graph and can reuse and summarize existing scores. The separate `october-graph` command prepares the graph when needed. Run it against a writable copy of the data if preserving the original cutoff.

## Report

- The [results summary](summary.md) opens with the G₂/H₂ comparison and the longer-training results, then covers the original G₁ study, later-withdrawn notes, and the historical replay.
- `report/results/` holds each `summary.json`, the deterministic `metrics.json` files, the camp, matched, dropped, and replay summaries, selection records for the original runs, and the snapshot and shard manifests. The selected depth-2 summaries and selection records are under `report/depth2/`.
- `report/figures/` holds the pipeline, the five-rater P/Q/R sketch, the signed-rater sample, the budget plot, the camp chart, the cutoff curves, and the month bars.

The `figures` command writes to `project/final/figures/` in the course checkout or `figures/` in a standalone clone. Without a local results directory or an explicit `RESULTS_ROOT`, it reads bundled summaries. The signed-rater plot needs the local July graph, rater ID map and rank-2 seed-0 factors; when those inputs are absent, it skips that plot.

Recall@K uses the December snapshot status as its outcome. Ranges across training runs cover seeds 0–4.

Matched summaries distinguish pooled recall (total captured positives divided by total positives across groups) from the note-count-weighted mean of group recalls. The [aggregate-matched analysis](report/depth2/september-matched.json) groups notes by count and mean. The [exact vote-mix analysis](report/followups/september_followups.json) fixes the counts of all three rating types. Rater identities can vary within either grouping. `positives_captured_draw_mean` is the mean number captured across tie draws; older reports call the same count `recall_draw_mean`. The descriptive replay counts only snapshot-Helpful notes whose first exit was Helpful by hour 48 and whose entire eligible rating pile was paid for. Its recall denominator is all snapshot-Helpful notes in the queue.

The snapshot records first, latest, and current statuses. A dropped note has a recorded Helpful status and a different snapshot status. Some intermediate Helpful statuses can be missing. New dropped reports include each method's completion status and the seed IDs that produced its rows.

## Code layout and parity checks

Within `community_notes_early_graph_triage/`:

- `data/` reads the December snapshot and writes typed `HeteroData` graphs and pool tables.
- `models/` defines the PyG `MessagePassing` encoders, neural heads, and factor models.
- `study/` fits and scores methods and dispatches CLI commands. `fit.py` is the December training loop; `train.py` is the separate synthetic/legacy loop. They share graph and loss helpers but not batching or selection policy.
- `report/` assembles summaries from saved scores or factors without refitting.

Use the same Python environment and CPU backend to compare two revisions. From each checkout, run `CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python scripts/check_parity.py capture <new-output-dir>`, using different output directories. Then run `PYTHONPATH=. python scripts/check_parity.py compare <before> <after>`. This compares loaded artifacts exactly, apart from code identity and timing or memory telemetry. To rescore the representative December 12-hour queue, set `DATA_ROOT` to the December data directory's root and pass `--december-results <previous-results-root>` to `capture`. This variant uses the saved G and R seed-0 checkpoints, reruns the deterministic baselines, and leaves the previous results untouched.
