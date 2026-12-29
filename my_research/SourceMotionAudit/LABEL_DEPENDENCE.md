# Does absolute pose performance depend on frame-aligned training labels?

We previously altered the loss, input scale, feature exchange and gradient routing, but all six held-source cells still lacked net configuration recovery. This audit asks a narrower, decision-relevant question: how much of the full-network absolute or configuration score actually depends on keeping the correct correspondence between CSI and pose *within* its recording during supervision? This complements inference-time shuffling, which cannot separate an encoder that never learned timing from one whose training benefited from it. It is not another candidate.

## Protocol and decision before running

Reproduce the unperturbed MatchedMomentPose baseline and compare five paired arms. From each sampled training recording, keep (1) correct XYZ, (2) one fixed random permutation of complete XYZ frames, (3) permuted centered configuration with true centroid timing, (4) permuted centroid with true centered configuration timing, or (5) the recording mean pose at every frame. The first four retain each component's within-recording label marginals; only the full shuffle preserves their joint distribution. The mean arm changes label variance and the effective noise/loss geometry; it is not an isolated timing intervention. Do not use the same intervention at validation or inference. Exactly the same balanced batches, source-label mean initialization, optimizer, sample count, model and update count as the prior eight-epoch screen. No E04 access. Seeds 42/43 and E01?E03 holdouts. Select checkpoints only using correctly aligned subjects in the fitting rooms. Test on disjoint subjects in the held room and report absolute, PA, root (joint zero), centered motion skill, centroid motion skill, and exact within-recording XYZ squared-error decomposition. Also report the fitted global mean pose as a no-CSI anchor.

Require aligned training to beat the full shuffle by at least 2 mm mean absolute MPJPE and in at least four of six cells to call timing materially useful for absolute performance in this screen. For attribution to a component require positive net dynamic skill and a mean improvement of at least one percentage point over the component's shuffled arm. If these fail, do not report equivalence: this budget can at most bound observed effects, not establish that no richer predictor can use timing. The next architecture should target an observed data/model benefit rather than treating either a smaller PA or improved dynamic alignment alone as a breakthrough.

## Results (2026-12-15)

Held-room MPJPE in mm. Means weight all six seed-room cells equally; the same three rooms recur across seeds.

| Seed | Held room | Aligned | Shuffle all | Shuffle shape | Shuffle centroid | Clip mean training | Fit global mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | E01 | 207.273 | 209.967 | 236.016 | 221.191 | 208.100 | 197.727 |
| 42 | E02 | 223.761 | 224.329 | 223.743 | 222.936 | 229.114 | 210.300 |
| 42 | E03 | 254.400 | 248.527 | 244.874 | 234.186 | 245.305 | 220.962 |
| 43 | E01 | 237.436 | 232.055 | 238.831 | 231.560 | 242.318 | 217.056 |
| 43 | E02 | 231.838 | 230.271 | 244.660 | 237.022 | 239.695 | 214.360 |
| 43 | E03 | 264.417 | 272.711 | 267.940 | 276.274 | 274.392 | 274.708 |
| Mean | | 236.521 | 236.310 | 242.677 | 237.195 | 239.821 | 222.519 |

| Training target | PA-MPJPE (mm) | Root error (mm) | Shape skill (%) | Centroid skill (%) |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 104.438 | 191.380 | -4.712 | -26.854 |
| Shuffle all | 103.774 | 189.935 | -2.697 | -26.433 |
| Shuffle shape | 103.897 | 202.573 | -1.021 | -20.509 |
| Shuffle centroid | 104.034 | 190.379 | -3.576 | -29.953 |
| Clip mean training | 103.798 | 195.952 | -3.635 | -25.080 |
| Fit global mean | 102.168 | 177.669 | 0.000 | 0.000 |

Aligned wins 3/6 against full shuffle and is 0.211 mm worse on the mean. It beats its clip-mean-trained counterpart by 3.300 mm (5/6), but that comparison changes target dispersion, so it cannot establish a timing effect. In the aligned arm all six cells are worse than constant for both configuration and centroid motion. Shuffling shape raises absolute MPJPE by 6.156 mm on average but also raises the mean within-recording centroid-bias squared term by 3,171 mm², while improving dynamic shape skill. This does not show that the shuffled arm loses recovered geometry: the paths share an encoder, and the mixed target alters the joint label distribution. Partial shuffles are interventions on supervision, not clean separators of the resulting prediction errors. Selected epochs differ in some cells, so results describe the complete source-selected training recipes. The aligned replicate of the prior unperturbed baseline differs by at most 1.285 mm in a held cell (same split and schedule, not a bitwise repeat).

**Decision:** no timing-dependent gain passes. The no-CSI fit mean beats the aligned model in 5/6 cells and by 14.002 mm on average. Preserve it as an explicit baseline in future absolute-coordinate screens, rather than treating an improvement over a weak neural control as sufficient; also keep full shuffle to test timing dependence. These results do not show all models fail to exploit timing, nor justify deploying clip-averaged labels. Avoid more shuffle variants. A defensible next step is to test whether learning absolute XYZ relative to a fixed fit-only mean can separate cross-recording localization gains from within-recording recovery, using controls that preserve one and remove the other. No E04 access and no formal training.

[Seed 42](label_dependence_42.json) · [Seed 43](label_dependence_43.json)

```powershell
python -B my_method/SourceMotionAudit/label_dependence.py --seed 42 --out my_method/SourceMotionAudit/label_dependence_42.json
python -B my_method/SourceMotionAudit/label_dependence.py --seed 43 --out my_method/SourceMotionAudit/label_dependence_43.json
```
