# Does localization suppress configuration through shared-gradient conflict?

Weak motion under ordinary training does not establish gradient interference. Use the unperturbed MatchedMomentPose architecture as a training diagnostic. The two exact shared-stem contributions to the same absolute MPJPE loss are obtained by differentiating through the position and centered-configuration paths separately. The ordinary arm adds them back; the intervention removes only the component of the position gradient that points against the configuration gradient, and rescales the sum to match the ordinary gradient norm on that batch. Heads retain their ordinary individual gradients. This is a one-sided diagnostic inspired by [PCGrad](https://arxiv.org/abs/2001.06782), not an architecture candidate. Negative cosines alone do not show that the ordinary summed gradient would increase the configuration-path contribution, so also report the fraction with `(g_position + g_shape) dot g_shape < 0`. These are raw pre-AdamW quantities, not the optimizer's actual effective directions or the gradient of a separate motion loss.

Two seeds (42/43), three E01-E03 holdouts; all fit and validation partitions, schedule, model capacity, initialized weights, number of updates and selection metric matched. Eight epochs, 32 sampled fit frames per clip, 50 evaluation frames. No E04 inputs or labels. First verify the ordinary gradient recomposes the same SGD update, then compare the held-room arms. Advance the hypothesis only if the ordinary raw update opposes the shape contribution on at least 10% of batches in four of six cells and the intervention reduces mean centered MPJPE by at least 1 mm, with positive time-aligned dynamic skill and no mean absolute MPJPE degradation. If this does not hold, do not add gradient-surgery variants based solely on cosine conflict.

## Results (2026-12-15)

Verified in float64 on an identical synthetic batch that summing the two branch contributions reproduces the ordinary SGD update; also checked that the intervention preserves gradient norm and removes opposition in a constructed conflicting pair. The training runs use AdamW. The fractions below use raw gradients before optimizer preconditioning and weight decay.

| Seed | Held room | Ordinary opposition (%) | Ordinary / protected absolute MPJPE (mm) | Ordinary / protected centered MPJPE (mm) |
| --- | --- | ---: | ---: | ---: |
| 42 | E01 | 26.85 | 207.239 / 207.152 | 118.372 / 118.352 |
| 42 | E02 | 20.52 | 223.747 / 222.477 | 120.304 / 120.158 |
| 42 | E03 | 25.00 | 254.249 / 240.293 | 119.472 / 117.993 |
| 43 | E01 | 23.26 | 237.390 / 245.580 | 123.220 / 121.246 |
| 43 | E02 | 21.18 | 231.800 / 235.290 | 115.272 / 114.967 |
| 43 | E03 | 20.72 | 264.395 / 272.673 | 118.131 / 118.437 |
| Equal-cell mean | | 22.92 | 236.470 / 237.244 | 119.129 / 118.525 |

Ordinary branch cosines were negative on 38.41% of batches on average; only 22.92% had a summed raw gradient pointing against the shape contribution. Protection improved centered MPJPE in five cells and mean PA-MPJPE from 104.441 to 103.957 mm. The mean centered gain was 0.603 mm, below the 1 mm criterion. Dynamic skill rose from -4.692% to -1.537% but remained negative in every cell, with mean correct-vs-rolled advantage changing from +0.110 to +0.128 percentage points. Mean centroid error rose from 199.298 to 200.039 mm, and absolute MPJPE worsened by 0.774 mm. Selected epochs differed in three cells, so these are comparisons of source-selected training runs, not fixed-epoch causal estimates of the intervention.

**Decision:** raw gradient interference exists in this backbone, but this protection trades some configuration error for worse absolute coordinates and does not restore useful motion. Do not nominate it or tune variants of the projection on these folds. The result concerns branch contributions to the absolute loss, not interference against a separately defined true-motion objective. No E04 access. [Seed 42](gradient_conflict_42.json) and [seed 43](gradient_conflict_43.json) include source-selection traces and held-subject results.

```powershell
python -B my_method/SourceMotionAudit/gradient_conflict.py --seed 42 --out my_method/SourceMotionAudit/gradient_conflict_42.json
python -B my_method/SourceMotionAudit/gradient_conflict.py --seed 43 --out my_method/SourceMotionAudit/gradient_conflict_43.json
```
