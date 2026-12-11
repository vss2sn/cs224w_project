# Article follow-ups

For the headline September comparison, run `python3 scripts/quick_start.py` from the repository root. The tables below point to the supporting analyses and their saved results.

| Question | Implementation | Saved results |
| --- | --- | --- |
| Does the graph add information within the same vote mix? Which notes account for its extra captures? | [Vote matching, timing and slot allocation](september_followups.py) | [September](september_followups.json) |
| What happens when review slots are reserved for sparsely rated notes? | [Sparse shortlists](sparse_shortlists.py) | [September and October](sparse_shortlists.json) |
| Does the 1% result hold with frozen weights and shifted cohort dates? | [Temporal transfer](temporal_transfer.py) | [Calendar and shifted windows](temporal_transfer.json) |
| Does a longer training window change the 1% shortlist? | [Training windows](training_window_transfer.py), [message masking](training_window_sparse.py) | [October fits](training_window_october.json), [November fits](training_window_november.json), [October masking](training_window_october_budgets.json), [November masking](training_window_november_budgets.json) |
| Can a shared embedding help unseen raters? | [Cold-start experiment](training_window_cold_start.py) | [October](cold_start_october.json), [November](cold_start_november.json) |

## Reproduce the September vote-mix comparison

To regenerate the September vote-matching and timing results, install the [project dependencies](../../README.md#setup) and set `DATA_ROOT`, `ARCHIVE_RESULTS_ROOT`, and `RESULTS_ROOT` to the prepared data, original fits, and depth-2 ablation fits described in the [reproduction guide](../../README.md#reproduce-the-selected-depth-2-reports). From the repository root, run:

```bash
python3 report/followups/september_followups.py --output /tmp/september_followups.json
```

## Reproduce the October and November training-window comparison

From the repository root, use the [project environment](../../README.md#setup) and point `DATA_ROOT` at the directory containing `communitynotes/`. The December 5 snapshot must contain `noteStatusHistory-00000.zip`, `ratings_pre_cutoff_48h.parquet`, and the prepared hour-12 graphs for the windows starting January 1, April 1, and July 1, 2026. The [full-study instructions](../../README.md#full-study) cover graph preparation.

For October, run the two training windows on the same five seeds. The original CPU runs used four PyTorch threads. The script writes `training_window_october.json` beside itself and caches the fitted weights under `../data/training_window_followup/`.

```bash
export OMP_NUM_THREADS=4
python3 report/followups/training_window_transfer.py --month october
```

For November, supply the local copy of the December release's final ratings shard listed in the [shard receipt](november_ratings_receipt.json). The preparation step checks the shard against the archived October ratings, then writes November's hour-12 ratings to the path below. The cache key includes the training graph signatures, training settings, PyTorch version, thread count, and a hash of the training script. Running both months with the same key lets November reuse October's fitted weights. Even a docstring edit to the training script produces a new cache key.

```bash
python3 report/followups/prepare_november_ratings.py /path/to/ratings-00008.zip
november_ratings=../data/training_window_followup/november_ratings_12h.parquet
python3 report/followups/training_window_transfer.py --month november --ratings "$november_ratings"
```

In each month's fit report, `extended_window_G2_gain_by_seed` gives the change in expected snapshot-Helpful captures from training on March–September instead of July–September, at 1% of the full queue. Positive values favor the longer window. The five-seed averages in `extended_window_G2_mean_gain` are about 4.2 captures in October and 24.4 in November.

To reproduce the unseen-rater and message-masking experiments, run the following commands after both monthly fits. They read the default checkpoint cache. The first two commands fit a shared vector for unseen raters. The last two replay both months from the saved weights. Regeneration writes the monthly JSON reports beside the scripts.

```bash
python3 report/followups/training_window_cold_start.py --month october
python3 report/followups/training_window_cold_start.py --month november --ratings "$november_ratings"
python3 report/followups/training_window_sparse.py
python3 report/followups/training_window_sparse.py --budgets
```

The [October](training_window_october_sparse.json) and [November](training_window_november_sparse.json) sparse reports rank notes with fewer than ten early ratings. The corresponding budget reports compare the same March–September fit with and without messages from raters who gained supervised training history in the longer window. Both passes use the original early rating counts and means.
