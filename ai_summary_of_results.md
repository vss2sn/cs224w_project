# Summary of results

At 12 hours after a note is written, many notes are still waiting in Needs More Ratings. The project ranks that waiting list. The goal is to put notes that later reach `CURRENTLY_RATED_HELPFUL` near the top, so the next raters see them before they see a newest-first list. Publishing a note to readers stays with X's scorer. The labels below come from the public Community Notes snapshot of 5 December 2026. September is the main test: notes created in July and August are used to fit the model, and notes created in September are scored. That queue has 102,229 notes still waiting at 12 hours, of which 3,305 later have snapshot status Helpful.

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

Newest-first is the deployed waiting list, and the graph model improves on it. The weakest run still places 81 eventually-Helpful notes in the top 1%, against 33, and 1,366 in the top 10%, against 311. The one-factor intercept, which is the publication score rather than the waiting-list order, places only 9 to 13 notes in the top 1%. Using it to staff raters would be worse than recency at the very top of this queue.

The early average is the comparison that depends on the budget. Thousands of notes share a perfect average, and 909 of the eventually-Helpful notes sit inside that tie. A lucky ordering of the tie can beat the graph model at 1% and at 5%. A typical ordering of the tie catches about 32 at 1%. By the top 10% the tie is exhausted: its best ordering still stops at 909, and the graph model's weakest run catches 1,366.

Those full-list cuts mix notes that have no ratings yet with notes that already have many. Of the 3,305 eventually-Helpful notes, 2,877 already have 10 or more ratings at hour 12. The other bins hold 21, 28, 94, and 285. Inside a bin the cut is a fraction of that bin. In the bins below 10 ratings, count and the early average are mostly one tied score, so a single recall there is a draw.

Inside the 10-or-more bin there are 42,603 notes. A random tenth of that bin would catch about 288 of its 2,877 eventually-Helpful notes. The top tenth is 4,260 notes. Sorting by count catches 133. Newest-first catches 269. The early average catches 709, and 23 notes are tied at that boundary, so this is a stable order rather than the wide tie on the full list. The graph model's five runs catch 560 to 853, a range that includes 709. The one-factor intercept catches 807 to 850, and the two-factor intercept catches 808 to 833. Both sit above the early average. On the notes that already have many ratings, the factorization leads, and the graph model's range covers the early average.

A second ranking check holds the early statistics fixed. Notes are grouped by the same early rating count and the same early helpfulness total. Inside such a group, count, average, and a small network that sees only those two numbers are tied, so their ordering is a coin flip. Across 268 groups the coin flip catches about 10% of the Helpful notes in the top tenth of each group. The graph model's five runs catch 18% to 21%. The factorization intercepts stay at the coin flip. The gain is who has already rated the note.

The same full-list pattern appears when the test month is March, June, or October. October uses the July–August model with no further training. Extra machinery does not raise the September ranking: a second hop, a wider vector, reason tags, and the quality-sensitive factorization land in the same range as the plain graph model, or below it. A third factor axis fits the ratings worse than two axes, so it is not used to rank the queue.

## The label is X's status

The 3,305 notes are notes whose snapshot status is `CURRENTLY_RATED_HELPFUL`. That status is the output of X's existing formula after more ratings have arrived. The project is trying to predict that formula's later answer from the ratings available at hour 12. This is the goal the proposal set, and the ranking table is the result against that goal.

The distinction to state beside the table is that the formula is not a reader's judgment. A note can be accurate and never earn the status, because X requires raters who usually disagree to agree. A note can earn the status and still be a weak note for a reader. Saying this keeps the result from being read as "these are the most useful notes." It does not change what the project measured, and it does not weaken the comparison with newest-first on that measurement.

## Notes that are later withdrawn

Some notes are shown as Helpful and later taken down. They are not part of the 3,305, and they are not subtracted from it. They are a second count: how many such notes sit in the same short list. On September the graph model places more of them in the top 1% than newest-first does. Paired by seed, the top 1% contains:

| Run | Helpful on the snapshot | Later withdrawn |
|---|---:|---:|
| Newest-first | 33 | 5 |
| Graph, seed 0 | 239 | 72 |
| Graph, seed 1 | 198 | 66 |
| Graph, seed 2 | 81 | 73 |
| Graph, seed 3 | 142 | 87 |
| Graph, seed 4 | 201 | 89 |

Every seed still has more snapshot-Helpful notes than newest-first. If the withdrawn notes are subtracted one-for-one, four seeds stay ahead of newest-first's net of 28. Seed 2 does not: 81 minus 73 is 8. At the top 5% and the top 10%, every seed stays ahead after that subtraction. The weakest top-10% net is 945, against 239 for newest-first. The withdrawn notes are a real cost of the graph model's list. On the budgets above 1%, and on four of the five seeds at 1%, the Helpful-note gain is larger than that cost.

## Why the replay is not a criterion

The proposal also described a replay: spend a budget of later ratings in ranked order and ask whether Helpful notes finish sooner. The computed replay does not answer that. Each rating that arrived after hour 12 stays on the note that received it. The procedure buys those piles in score order, and a note counts only when it ended Helpful and the budget covered its entire pile. The first pile the budget cannot cover ends the walk. The hours attached to a counted note are the historical hours from creation to Helpful. No rating is moved earlier, and no rater is sent to a different note.

That procedure favors notes that were already close to finished, because their remaining piles are short. The staffing question favors notes that still need raters and look likely to become Helpful, which often still have a long pile ahead of them. A model can win the ranking and lose the replay for that reason. At a 1% budget the early average fully pays 94 Helpful notes, the two-factor score pays 72 to 91, and the graph model pays 2 to 62. Those numbers are informative. They show that "will later be Helpful" and "is about to finish" are different orders. They are not a test of the queue the project set out to build, and they do not offset the ranking result.
