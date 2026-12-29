# Real signed motion: fit and transfer audit

The previous short screen recovered a planted scalar but barely fit real articulated motion. This audit removes translation and static within-recording posture from supervision and gives a larger frame encoder many more updates on four subjects. This is a diagnostic, not a candidate: targets require recording-level labels during training and the output is a signed residual, not absolute pose. At inference the network sees only the corresponding CSI frame; per-clip centering of predictions is for the metric only.

Seeds 42 and 43 hold out E02. Fit on the first two P3 training subjects in each remaining room, all actions, samples 0, 4, ..., 284. Compare the final checkpoint after 20 epochs, 64 frames/update, AdamW 0.001. The alignment-negative arm trains on independent within-recording frame permutations, retaining target marginals. Score correctly timed labels on fit frames, interleaved withheld frames from the same recordings, P3 validation subjects from fitting rooms, and P3 validation subjects in the held room. No use of either validation set for selection, and no E04 access. Evaluate the shuffled arm separately against its actual training labels to assess ability to memorize.

Decision before running: treat >5% energy reduction over constant output and >5 percentage point advantage over the shuffled arm in both seeds as evidence of meaningful recovery at that tier, also requiring positive alignment vs rolled predictions. Interpret interleaved transfer as continuity within familiar recordings, not independent cross-person evidence. If only fitting/interpolation passes, prioritize what changes between people or recordings. If no tier passes, avoid additional supervised head tweaks without evidence of stronger input cues. Any positive residual result still requires a full XYZ model and absolute MPJPE comparisons before candidacy.

## Results

All models have 724,883 trainable parameters. Reported skill is percentage reduction in centered dynamic squared error versus a constant prediction; negative values are worse.

| Seed | Labels | Fit frames | Interleaved | New people in fit rooms | Held E02 |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Aligned | +0.724 | +0.624 | -0.146 | -0.013 |
| 42 | Shuffled | +0.001 | -0.003 | -0.008 | -0.002 |
| 43 | Aligned | +0.793 | +0.626 | -0.045 | +0.020 |
| 43 | Shuffled | +0.005 | +0.006 | +0.002 | +0.002 |

Aligned training beats shuffled on fit and interleaved frames and beats rolled predictions there by 0.76–1.03 percentage points. This supports weak sequence-specific correspondence, not meaningful motion recovery under the prespecified threshold. Shuffled models also recover only 0.017–0.022% against their own shuffled training labels; this budget did not establish arbitrary memorization capacity. Little motion is extracted before any transfer, and no consistent gains survive to new people. Both seeds hold out the same room, so they are not two independent environment tests.

**Decision:** no tier passes; do not nominate this model or assume a better XYZ head would resolve the bottleneck. Stronger single-frame fitting at this scale did not establish a useful signal, but neither this result nor the synthetic control bounds what other input representations can recover. A bounded next diagnostic should isolate information discarded by per-frame normalization, keeping frame alignment, architecture and training budget matched; it is not yet a reason to adopt raw amplitude. No E04 reads or formal training.

Results and subject manifests: [seed 42](real_motion_E02_42.json), [seed 43](real_motion_E02_43.json).

```powershell
python -B my_method/SourceMotionAudit/fit_real_motion.py --seed 42 --room E02 --out my_method/SourceMotionAudit/real_motion_E02_42.json
python -B my_method/SourceMotionAudit/fit_real_motion.py --seed 43 --room E02 --out my_method/SourceMotionAudit/real_motion_E02_43.json
```
