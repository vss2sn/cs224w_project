# Selected depth-2 results

These summaries use the 5 December 2026 Community Notes snapshot and the 12-hour cutoff. The queue contains notes with no recorded exit from Needs More Ratings by the cutoff. Recall is measured against the snapshot’s Helpful status.

- [August selection](august-selection.json) records the mean validation losses and frozen schedules. The graph model uses one graph hop and a scoring MLP with two hidden layers.
- [September subgroup results](september-subgroup.json) include the global queue attribution and local budgets. The full queue has 102,229 notes and 3,305 snapshot-Helpful notes. The sparse queue has 59,626 notes and 428 snapshot-Helpful notes.
- [Matched groups](september-matched.json), [dropped-note sensitivity](september-dropped.json), and [shortlist overlap](september-overlap.json) report the additional comparisons from the same September scores.
- [Trained-rater coverage and timing](september-rater-coverage.json) compares the depth-2 models within sparse coverage groups and reports how quickly the full-queue gains reached Helpful under historical rating allocation.
- [October transfer](october-transfer.json) uses the frozen July–August checkpoints and the historical October queue.

The [reproduction guide](../../README.md#reproduce-the-selected-depth-2-reports) describes the required cutoff data and saved per-note score bundles. The summaries in this directory are the portable results for the report.
