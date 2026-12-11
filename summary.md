# Summary of results

TL;DR: At 12 hours, every graph model run put more notes that were Helpful in the December snapshot near the front of the September waiting list than newest-first, the order X shows today. On that full queue it also beat rating count and the one- and two-factor intercepts. That ordering would put eventual Helpful notes in front of raters sooner than newest-first, allowing the notes to reach Helpful sooner (which was the goal of the project), subject to raters not changing whether they vote or their opinion based on queue ordering—beyond the scope of this project, and likely measurable only with a live experiment on Twitter/X.

The project ranks notes with no recorded exit from Needs More Ratings by hour 12. Notes that left this status and returned by hour 12 are outside the cohort. Publishing a note to readers stays with X's scorer. The labels come from the public Community Notes snapshot of 5 December 2026. The model fits on notes created in July and August and scores notes created in September. The September cohort contains 102,229 notes, of which 3,305 have snapshot status Helpful.

The graph model gives each rater a learned vector from the other notes they have rated, then scores a waiting note from the raters who have already arrived, together with the early rating count and the early average. It is compared with newest-first, which is the order X shows on the waiting list, with the early rating count, with the early average, and with the one-factor and two-factor intercepts in the same family as X's publication score. The graph model is trained five times. The ranges below are those five runs. The JSON files under `report/results/` are the source for the full-list counts and for the count, average, and newest-first bins. The graph and factor bins are in the seed JSON under `project/final/results/2026-07-01/cutoff_12/`.

## The ranking metric

Ranking cuts the waiting list at a budget and counts how many of the 3,305 eventually-Helpful notes fall inside the cut. The top 1% is about 1,000 notes, the top 5% about 5,100, and the top 10% about 10,200. A rule that ordered notes at random would catch about 33, 165, and 330 of them. This count is the project's criterion. A higher count means the short list is richer in notes the scorer will later call Helpful.

On September, the graph model catches more of those notes than newest-first, the rating count, and both factorization scores, at every budget:

| Rule | Top 1% | Top 5% | Top 10% |
|---|---:|---:|---:|
| Newest-first | 33 | 170 | 311 |
| Rating count | 20 | 182 | 542 |
| Early average, typical tie-break | 32 | 159 | 319 |
| Early average, luckiest tie-break | 909 | 909 | 909 |
| One-factor intercept | 9–13 | 219–232 | 522–546 |
| Two-factor intercept | 11–19 | 252–276 | 570–598 |
| Graph model | 81–239 | 690–936 | 1,366–1,499 |

The graph model improves on newest-first as a ranking. The weakest run still places about 81 snapshot-Helpful notes in the top 1%, against 33, and 1,366 in the top 10%, against 311. The simplified one-factor intercept places only 9 to 13 notes in the top 1%, making it worse than newest-first on this ranking metric.

The early average is the comparison that depends on the budget. The perfect-score tie contains 29,165 notes, 909 of them snapshot-Helpful. A lucky ordering of the tie can beat the graph model at 1% and at 5%. A typical ordering catches about 32 at 1%. At 10%, the baseline still draws its 10,223 slots from that same tie. Even its best possible ordering can capture only 909 snapshot-Helpful notes, while the graph model's weakest run captures 1,366.

Those full-list cuts mix notes that have no ratings yet with notes that already have many. Of the 3,305 eventually-Helpful notes, 2,877 already have 10 or more ratings at hour 12. The other bins hold 21, 28, 94, and 285. Inside a bin the cut is a fraction of that bin. In the bins below 10 ratings, count and the early average are mostly one tied score, so a single recall there is a draw.

Inside the 10-or-more bin there are 42,603 notes. A random tenth of that bin would catch about 288 of its 2,877 eventually-Helpful notes. The top tenth is 4,260 notes. Sorting by count catches 133. Newest-first catches 269. The early average catches 709, and 23 notes are tied at that boundary, so this is a stable order rather than the wide tie on the full list. The graph model's five runs catch 560 to 853, a range that includes 709. The one-factor intercept catches 807 to 850, and the two-factor intercept catches 808 to 833. Both sit above the early average. On the notes that already have many ratings, the factorization leads, and the graph model's range covers the early average.

August validation selects depth-2 (480 steps; mean Recall@1% 6.98%) over depth 1 (780 steps; 5.21%). The full-queue gain sits in the 10+ bin. On the sparse `<10` queue (59,626 notes, 428 positives, 596 slots), depth-2 count-and-mean is the strongest tested method: 32.114 expected Helpful captures on every seed (all slots inside a 631-note tie), versus about 22.2 and 21.3 for depth-1 and depth-2 G. Under a one-point penalty for later-dropped notes at the full-queue 1% budget, depth-2 H averages about 174 net captures versus 168 for depth-2 G. Independently August-tuned ablations selected 7,600 steps for H (the cap), 1,120 for graph-only, and 600 for graph+mean (3.53% Recall@1%); removing the explicit count lands near graph-only among these runs. October transfer: depth-2 G 7.17%, H 6.05%, depth-1 G 5.76%. A rating-count-dependent hybrid remains future work. Artifacts: `project/final/results_next`.

A second ranking check matches notes on early rating count and total helpfulness. Count, average, and a small network that sees only those two numbers tie within each group. Taking the top tenth of each of the 268 groups, G captures **12.26–13.33% of all snapshot-Helpful notes in those groups** across five runs, versus **9.96%** for random tie-breaking. The note-count-weighted average of the individual group recalls is **18.38–21.22%** for G and **9.99%** for the random tie. Rank-1 and rank-2 intercepts also beat the pooled random tie on every seed, with ranges of **10.56–12.95%** and **11.92–12.55%** that overlap G’s. The comparison shows that G uses information beyond count and mean. It does not isolate rater identity: two Somewhat Helpful votes have the same count and total as one Helpful and one Not Helpful vote, but the typed encoder can distinguish them.

The same full-list pattern appears when the test month is March, June, or October. October uses the July–August model with no further training. These are retrospective comparisons by note creation month: training and validation use outcomes from the December snapshot, including outcomes that were not yet known at the start of the test month. October is therefore not a point-in-time backtest of a model that could have been frozen before October. Extra machinery does not raise the September ranking: a second hop, a wider vector, reason tags, and the quality-sensitive factorization land in the same range as the plain graph model, or below it. A third factor axis fits the ratings worse than two axes, so it is not used to rank the queue.

## The label is X's status

The 3,305 notes are notes whose snapshot status is `CURRENTLY_RATED_HELPFUL`. That status is the output of X's existing scorer. The project tests whether the ratings available at hour 12 can prioritize notes that will have that status in the snapshot. That is the measurable ranking part of the proposal; the broader operational aim was to get Helpful notes resolved sooner.

The distinction to state beside the table is that the formula is not a reader's judgment. A note can be accurate and never earn the status, because X requires raters who usually disagree to agree. A note can earn the status and still be a weak note for a reader. Saying this keeps the result from being read as "these are the most useful notes." It does not change what the project measured, and it does not weaken the comparison with newest-first on that measurement.

## Notes that are later withdrawn

A separate count covers notes with a recorded Helpful status and a different snapshot status. The snapshot can omit intermediate Helpful statuses. In September, the graph model places more notes with a recorded withdrawal in the top 1% than newest-first does. The counts by seed are below.

| Run | Helpful on the snapshot | Later withdrawn |
|---|---:|---:|
| Newest-first | 33 | 5 |
| Graph, seed 0 | 239 | 72 |
| Graph, seed 1 | 198 | 66 |
| Graph, seed 2 | 81 | 73 |
| Graph, seed 3 | 142 | 87 |
| Graph, seed 4 | 201 | 89 |

Snapshot-Helpful counts already exclude notes that reached Helpful but lost it by the snapshot. As a stricter check, subtract one additional point per withdrawn note. At the top 1%, four seeds still beat newest-first's net of 28; seed 2 does not (about 81 minus 73 is about 8). At the top 5% and 10%, all five graph runs still win. The weakest top-10% net is 945, against 239 for newest-first. The tradeoff matters most at the smallest budget; it does not erase the broader ranking gain.

## What this could mean for time to Helpful

In September, 4.69% of unresolved notes with 10+ ratings first exited as Helpful in the 12 hours after cutoff, compared with 0.24% of notes with fewer than 10 ratings. About 39 of the 58 net expected snapshot-Helpful captures that depth 2 added at the global 1% budget came from notes that reached Helpful during those next 12 hours. Within the sparse queue, the depth-2 graph led count-and-mean when all early ratings came from trained raters (13.46% vs. 9.10% recall), and count-and-mean led with partial coverage (5.18% vs. 2.84%). Each coverage group uses its own 1% budget. The fully covered group has 52 snapshot-Helpful notes. [Coverage and timing results](report/depth2/september-rater-coverage.json)

The graph consistently moves more notes that are Helpful in the snapshot toward the front of the queue. If raters work from that queue, their attention goes to those notes earlier. If that earlier exposure brings forward enough of the same votes for X's scorer to act, those notes could reach Helpful sooner. That depends on how raters allocate limited attention and whether they vote the same way after being redirected. Measuring the effect would require a live randomized experiment on X comparing queues and recording time to Helpful. This project had historical public data, not the ability to change the live queue.

## What the historical replay measures

The proposal also described a replay: spend a budget of later ratings in ranked order and ask whether Helpful notes finish sooner. The computed replay does not answer that. Ratings observed after hour 12 and by hour 48, before the first status exit, stay on the notes that received them. The procedure buys those piles in score order. A fully paid note counts only if it was Helpful in the snapshot and its first exit from Needs More Ratings was Helpful by hour 48. The denominator is all snapshot-Helpful notes in the queue. The first pile the budget cannot cover ends the walk. No rating is moved earlier, and no rater is sent to a different note.

That procedure favors notes whose remaining observed rating piles were short. A model can win the ranking and lose the replay: at a 1% rating budget, the early average pays for about 94 eligible positives, the two-factor score pays for 72 to 91, and the graph model pays for about 2 to 62. The replay shows that ranking for later Helpful status is different from ranking for low remaining rating cost. It neither erases the ranking gain nor measures a live speedup.
