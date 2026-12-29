# Can predicted centroid motion distinguish two true positions?

This calibration uses the frozen GraphPose-Fi source archives. Give the ranking rule two centroids from different frames of the same recording. One matches the current frame. The ranking rule chooses the centroid nearest the prediction. Evaluate the original direct prediction, its constant recording mean, and predictions whose time-varying components have been shifted. An additional diagnostic uses the true recording mean as a shared location anchor. This anchor and the two candidates use validation labels strictly to test the geometry of the scoring problem.

Evaluate seeds 42–44 on the 162 validation recordings per seed across E01–E03. Use the same 50 sampled frames and all four offsets as the configuration test. Report by room and subject as well as the nine-cell equal-weight pooled score. Compare each condition to its own time-shifted predictions to preserve the location anchor and dynamic amplitude. This keeps time alignment distinct from the effect of an improved location anchor. An aligned result that exceeds every fixed shift and the corresponding constant baseline by at least 3 percentage points in six cells supports a transferable scoring signal within these source validation recordings. A pass restricted to a true anchor identifies sensitivity to location error. The frozen encoders saw all three rooms during training, so an evaluation by room measures heterogeneity within the source domain. No data from E04 are required.

## Observed source accuracy

| Location anchor | Aligned (%) | Constant (%) | Gain over strongest control (pp) | Cells meeting 3 pp |
| --- | ---: | ---: | ---: | ---: |
| Predicted recording mean | 52.748 | 50.016 | 2.093 | 2/9 |
| True recording mean | 53.113 | 50.042 | 2.366 | 3/9 |

The mean of the nine geometry-only comparison cells for centered skeletons was 50.855%. For centroids, the aligned result exceeded the strongest control in all nine cells, but neither anchor met the six-cell threshold. A true recording anchor increased the aligned comparison rate by 0.365 percentage points on average. This is an oracle comparison over two labeled frames and is sensitive to the distribution of their separations. It provides a positive timing reference for an absolute-position score, with a small effect. The true-anchor result gives little support for solving the comparison by changing only the recording offset. The source weak signal needs a directional and displacement-scale audit. The evaluation used all three source GraphPose-Fi archives and saved per-room and per-subject results.

```powershell
python -B my_method/SourceMotionAudit/centroid_candidate_control.py --out my_method/SourceMotionAudit/centroid_candidate_control.json
```

[Result](centroid_candidate_control.json)
