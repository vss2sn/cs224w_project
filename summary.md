# Summary of results

At hour 12, G₂ retrieved the most snapshot-Helpful notes among the methods in the main September comparison at a 1% review budget. On the full queue of 102,229 unresolved notes, G₂ filled 1,022 slots with an average of **230.6 Helpful notes**, compared with **205.9 for H₂** and **33.0 for newest-first**. Those totals correspond to 6.98%, 6.23%, and 1.00% of the 3,305 September positives. Each trained-model count averages five runs and gives fractional credit for ties at the shortlist boundary. [September results](report/depth2/september-subgroup.json)

G₂ combines a learned vector from each note's early raters with its rating count and mean helpfulness. H₂ uses the same two aggregates and the same scoring-head depth. August validation selected the training steps, and the final models were fitted on July and August together. Both the September and October queues were scored with those frozen weights. At 1% in October, G₂ reached 7.17% recall and H₂ reached 6.05%. H₂ retrieved more Helpful notes at the wider 5% and 10% budgets in both months. [Calendar and shifted-cohort results](report/followups/temporal_transfer.json)

X's Community Notes system assigns the official statuses. A note entered the study queue if it had no recorded exit from Needs More Ratings by hour 12. A positive was a note marked `CURRENTLY_RATED_HELPFUL` in the December 5, 2026 snapshot. Training labels also came from that snapshot, so the comparisons are retrospective.

## What the graph adds

Among September notes with identical counts of Helpful, Somewhat Helpful, and Not Helpful votes, each method selected the top tenth of each group. H₂ tied every note within a group. Across the same 5,851 slots, G₂ retrieved 241.7 Helpful notes on average and H₂ retrieved 189.3. G₂ led in all five runs. Rater history helped order notes that the early vote mix alone could not distinguish. [Exact vote-mix results](report/followups/september_followups.json)

The eligible queue also matters. When each model chose only among the 59,626 September notes with fewer than ten early ratings, 1% meant 596 slots. H₂ retrieved 32.1 Helpful notes to G₂’s 21.3 and also led in October's under-ten queue. In the full September queue, about 230 of G₂’s 230.6 expected Helpful captures came from notes with at least ten early ratings. [Sparse shortlists](report/followups/sparse_shortlists.json) · [Full-queue results by rating count](report/depth2/september-subgroup.json)

## Does a longer training history help?

A separate experiment compared G₂ fits trained on July–September and March–September. Paired fits started from the same weights for each seed and trained for 480 steps. Extending training added **4.2 ± 12.1** expected Helpful captures in October's full-queue top 1% and **24.4 ± 10.4** in November's. The ± values are sample standard deviations of five paired differences. Three seeds improved in October and all five improved in November. [October fits](report/followups/training_window_october.json) · [November fits](report/followups/training_window_november.json)

With the longer-window weights held fixed, restoring messages from raters who gained supervised training history changed captures by −15.1 in October and +23.1 in November. Those are changes from switching specific messages on in one fitted model. The figures above compare two separately trained models. [October message masking](report/followups/training_window_october_budgets.json) · [November message masking](report/followups/training_window_november_budgets.json)

## Original one-hidden-layer comparison (G₁)

The graph rows and seed ranges in the following table refer to G₁. G₁ and G₂ each use one graph hop. Their subscripts count hidden layers in the scoring head.

Ranking cuts the waiting list at a budget and counts how many of the 3,305 eventually-Helpful notes fall inside the cut. The top 1% is about 1,000 notes, the top 5% about 5,100, and the top 10% about 10,200. A rule that ordered notes at random would catch about 33, 165, and 330 of them. This count is the project's criterion. A higher count means the short list is richer in notes the scorer will later call Helpful.

In September, G₁ catches more of those notes than newest-first, the rating count, and both factorization scores, at every budget:

| Rule | Top 1% | Top 5% | Top 10% |
|---|---:|---:|---:|
| Newest-first | 33 | 170 | 311 |
| Rating count | 20 | 182 | 542 |
| Early average, typical tie-break | 32 | 159 | 319 |
| Early average, luckiest tie-break | 909 | 909 | 909 |
| One-factor intercept | 9–13 | 219–232 | 522–546 |
| Two-factor intercept | 11–19 | 252–276 | 570–598 |
| G₁ | 81–239 | 690–936 | 1,366–1,499 |

The graph model improves on newest-first as a ranking. The weakest run still places about 81 snapshot-Helpful notes in the top 1%, against 33, and 1,366 in the top 10%, against 311. The simplified one-factor intercept places only 9 to 13 notes in the top 1%, making it worse than newest-first on this ranking metric.

The early average is the comparison that depends on the budget. The perfect-score tie contains 29,165 notes, 909 of them snapshot-Helpful. A lucky ordering of the tie can beat the graph model at 1% and at 5%. A typical ordering catches about 32 at 1%. At 10%, the baseline still draws its 10,223 slots from that same tie. Even its best possible ordering can capture only 909 snapshot-Helpful notes, while the graph model's weakest run captures 1,366.

Those full-list cuts mix notes that have no ratings yet with notes that already have many. Of the 3,305 eventually-Helpful notes, 2,877 already have 10 or more ratings at hour 12. The other bins hold 21, 28, 94, and 285. Inside a bin the cut is a fraction of that bin. In the bins below 10 ratings, count and the early average are mostly one tied score, so a single recall there is a draw.

Inside the 10-or-more bin there are 42,603 notes. A random tenth of that bin would catch about 288 of its 2,877 eventually-Helpful notes. The top tenth is 4,260 notes. Sorting by count catches 133. Newest-first catches 269. The early average catches 709, and 23 notes are tied at that boundary, so this is a stable order rather than the wide tie on the full list. The graph model's five runs catch 560 to 853, a range that includes 709. The one-factor intercept catches 807 to 850, and the two-factor intercept catches 808 to 833. Both sit above the early average. Both factorization ranges overlap the G₁ range at this budget. Their advantage over early average is consistent across the five fits.

August validation selected 480 steps for G₂ and 780 for G₁. On the September holdout, mean Recall@1% was 6.98% for G₂ and 5.21% for G₁. The full-queue gain sits in the 10+ bin. On the sparse `<10` queue (59,626 notes, 428 positives, 596 slots), depth-2 count-and-mean is the strongest tested method: 32.114 expected Helpful captures on every seed (all slots inside a 631-note tie), versus about 22.2 and 21.3 for depth-1 and depth-2 G. Under a one-point penalty for later-dropped notes at the full-queue 1% budget, depth-2 H averages about 174 net captures versus 168 for depth-2 G. Independently August-tuned ablations selected 7,600 steps for H (the cap), 1,120 for graph-only, and 600 for graph+mean (3.53% Recall@1%); removing the explicit count lands near graph-only among these runs. A rating-count-dependent hybrid remains future work. [Depth-2 reports](report/depth2/README.md)

A second ranking check matches notes on early rating count and total helpfulness. Count, average, and a small network that sees only those two numbers tie within each group. Taking the top tenth of each of the 268 groups, G captures **12.26–13.33% of all snapshot-Helpful notes in those groups** across five runs, versus **9.96%** for random tie-breaking. The note-count-weighted average of the individual group recalls is **18.38–21.22%** for G and **9.99%** for the random tie. Rank-1 and rank-2 intercepts also beat the pooled random tie on every seed, with ranges of **10.56–12.95%** and **11.92–12.55%** that overlap G’s. The comparison shows that G uses information beyond count and mean. It does not isolate rater identity: two Somewhat Helpful votes have the same count and total as one Helpful and one Not Helpful vote, but the typed encoder can distinguish them.

The same full-list pattern appears when the test month is March, June, or October. October uses the July–August model with no further training. These are retrospective comparisons by note creation month: training and validation use outcomes from the December snapshot, including outcomes that were not yet known at the start of the test month. October is therefore not a point-in-time backtest of a model that could have been frozen before October. Extra machinery does not raise the September ranking: a second hop, a wider vector, reason tags, and the quality-sensitive factorization land in the same range as the plain graph model, or below it. A third factor axis fits the ratings worse than two axes, so it is not used to rank the queue.

## Notes that are later withdrawn

A separate count covers notes with a recorded Helpful status and a different snapshot status. The snapshot can omit intermediate Helpful statuses. In September, G₁ places more notes with a recorded withdrawal in the top 1% than newest-first does. The counts by seed are below.

| Run | Helpful on the snapshot | Later withdrawn |
|---|---:|---:|
| Newest-first | 33 | 5 |
| G₁, seed 0 | 239 | 72 |
| G₁, seed 1 | 198 | 66 |
| G₁, seed 2 | 81 | 73 |
| G₁, seed 3 | 142 | 87 |
| G₁, seed 4 | 201 | 89 |

Snapshot-Helpful counts already exclude notes that reached Helpful but lost it by the snapshot. As a stricter check, subtract one additional point per withdrawn note. At the top 1%, four seeds still beat newest-first's net of 28; seed 2 does not (about 81 minus 73 is about 8). At the top 5% and 10%, all five graph runs still win. The weakest top-10% net is 945, against 239 for newest-first. The tradeoff matters most at the smallest budget; it does not erase the broader ranking gain.

## What this could mean for time to Helpful

In September, 4.69% of unresolved notes with 10+ ratings first exited as Helpful in the 12 hours after cutoff, compared with 0.24% of notes with fewer than 10 ratings. About 39 of the 58 net expected snapshot-Helpful captures that G₂ added over G₁ at the global 1% budget came from notes that reached Helpful during those next 12 hours. Within the sparse queue, the depth-2 graph led count-and-mean when all early ratings came from trained raters (13.46% vs. 9.10% recall), and count-and-mean led with partial coverage (5.18% vs. 2.84%). Each coverage group uses its own 1% budget. The fully covered group has 52 snapshot-Helpful notes. [Coverage and timing results](report/depth2/september-rater-coverage.json)

At the 1% budget, G₂ and H₂ each retrieved about 92 September notes whose first Helpful status came after hour 24. Almost all of G₂’s average lead over H₂ came from notes that reached Helpful within the next 12 hours under the existing queue. [Historical timing](report/followups/september_followups.json)

The graph moves more snapshot-Helpful notes toward the front of the queue than newest-first. If raters work from that queue, their attention goes to those notes earlier. If that earlier exposure brings forward enough of the same votes for X's scorer to act, those notes could reach Helpful sooner. That depends on how raters allocate limited attention and whether they vote the same way after being redirected. Measuring the effect would require a live randomized experiment on X comparing queues and recording time to Helpful. This project had historical public data, not the ability to change the live queue.

## What the historical replay measures

The proposal also described a replay: spend a budget of later ratings in ranked order and ask whether Helpful notes finish sooner. The computed replay does not answer that. The graph model in this replay is G₁. Ratings observed after hour 12 and by hour 48, before the first status exit, stay on the notes that received them. The procedure buys those piles in score order. A fully paid note counts only if it was Helpful in the snapshot and its first exit from Needs More Ratings was Helpful by hour 48. The denominator is all snapshot-Helpful notes in the queue. The first pile the budget cannot cover ends the walk. No rating is moved earlier, and no rater is sent to a different note.

That procedure favors notes whose remaining observed rating piles were short. A model can win the ranking and lose the replay: at a 1% rating budget, the early average pays for about 94 eligible positives, the two-factor score pays for 72 to 91, and the graph model pays for about 2 to 62. The replay shows that ranking for later Helpful status is different from ranking for low remaining rating cost. It neither erases the ranking gain nor measures a live speedup.
