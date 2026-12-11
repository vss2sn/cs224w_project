# Article follow-ups

For the headline September comparison, run `python3 scripts/quick_start.py` from the repository root. The tables below point to the supporting analyses and their saved results.

| Question | Implementation | Saved results |
| --- | --- | --- |
| Does the graph add information within the same vote mix? Which notes account for its extra captures? | [Vote matching, timing and slot allocation](september_followups.py) | [September](september_followups.json) |
| What happens when review slots are reserved for sparsely rated notes? | [Sparse shortlists](sparse_shortlists.py) | [September and October](sparse_shortlists.json) |
| Does the 1% result hold with frozen weights and shifted cohort dates? | [Temporal transfer](temporal_transfer.py) | [Calendar and shifted windows](temporal_transfer.json) |
| Does a longer training window change the 1% shortlist? | [Training windows](training_window_transfer.py), [message masking](training_window_sparse.py) | [October fits](training_window_october.json), [November fits](training_window_november.json), [October masking](training_window_october_budgets.json), [November masking](training_window_november_budgets.json) |
| Can a shared embedding help unseen raters? | [Cold-start experiment](training_window_cold_start.py) | [October](cold_start_october.json), [November](cold_start_november.json) |

To regenerate the September vote-matching and timing results, install the [project dependencies](../../README.md#setup) and set `DATA_ROOT`, `ARCHIVE_RESULTS_ROOT`, and `RESULTS_ROOT` to the prepared data, original fits, and depth-2 ablation fits described in the [reproduction guide](../../README.md#reproduce-the-selected-depth-2-reports). From the repository root, run:

```bash
python3 report/followups/september_followups.py --output /tmp/september_followups.json
```

The November analyses also use the [November ratings preparation script](prepare_november_ratings.py) and [shard receipt](november_ratings_receipt.json). The training-window scripts use a checkpoint cache in `../data/training_window_followup/` relative to the code repository root. The October and November fit reports identify the checkpoint signature used for the masking and cold-start analyses.
