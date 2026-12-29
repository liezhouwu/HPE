# End-to-end motion-screen calibration (2026-12-15)

**Question.** Does the six-epoch SharedReferencePose screen learn a known dynamic signal at all? On real data, does explicitly supervising synchronized pose differences improve held-room predictions for reasons that require the correct pairings?

**Protocol.** Fit the same plain two-head network end to end from the same initialization in each arm. Use P3 seeds 42 and 43, three held-source-room folds per seed, 32 training and 50 evaluation frames per recording, AdamW at 0.001, six epochs and 128 frames per update. Train batches shuffle nonoverlapping pairs of adjacent sampled frames within recordings. Select by absolute MPJPE on validation subjects in the training rooms only. Report all six held cells with equal weight. No E04 data, temporal context at inference, or warm starts. The changed batching means the real frame-only control must be taken from this run, not the prior screen.

**Known-signal controls.** Replace real pose labels with a zero-centroid rank-one synthetic displacement, with an independently randomized sinusoid per recording. For the positive arm, write complementary copies of the scalar into two fixed subcarrier ranges of one receive chain; the negative arm retains unmodified CSI with identical synthetic labels. Both arms use the frame-only loss. This detects a gross pipeline, metric or optimization failure for an easy observable signal, not the sensitivity threshold for realistic CSI signals.

**Real CSI controls.** Keep labels unchanged. Compare frame-only absolute MPJPE loss, the same loss plus unit-weight error on the signed centered joint displacement, and the same pair loss with target displacements circularly rotated by five pair slots within each recording. The last arm retains the marginal displacement targets and the gradient path but changes their pairing; recurring gestures can produce accidental alignment. A timing-specific mechanism would need to improve on both controls and recover net motion over the constant-prediction counterfactual.

| Arm | Held MPJPE (mm) | Held PA-MPJPE (mm) | Held articulation skill (%) | Selected train articulation skill (%) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic signal present | 2.167 | 0.460 | 99.963 | 99.966 |
| Synthetic signal absent | 60.001 | 42.758 | -0.001 | -0.000 |
| Real frame-only | 231.307 | 102.465 | -0.593 | -0.516 |
| Real aligned differences | 230.689 | 102.165 | -0.076 | +0.017 |
| Real shifted differences | 230.862 | 102.165 | -0.074 | -0.028 |

**Interpretation.** Known-signal skill exceeded 99.94% in every positive fold and stayed within 0.003% of zero in every negative fold. For real CSI, aligned differences improved MPJPE by 0.618 mm versus frame-only (2/6 wins) and 0.172 mm versus shifted (3/6). Both difference arms reduce excess motion error relative to frame-only, but aligned supervision does not separate from shifted on mean configuration skill, and their held PA-MPJPEs are effectively identical. At the final epoch the aligned arm's fit skill was only +0.015% on average, so source-room transfer alone does not explain the weak response. The outcome is consistent with a loss discouraging unhelpful variation; it does not establish useful timing recovery or identify the underlying bottleneck. Do not advance difference supervision as a method or repeat coefficient variants based on this result.

**Next decision.** Test whether a stronger encoder can learn meaningful within-recording geometry from real CSI even on a small fitting subset with enough updates. Compare correctly timed labels with within-recording shuffled labels; measure fit separately from new subjects in the same room and from the held room. This separates the ability to fit real signed motion from the ability to transfer it. A synthetic carrier or memorization is not candidate evidence.

```powershell
python -B my_method/SourceMotionAudit/calibrate_screen.py --seed 42 --out my_method/SourceMotionAudit/calibrate_screen_42.json
python -B my_method/SourceMotionAudit/calibrate_screen.py --seed 43 --out my_method/SourceMotionAudit/calibrate_screen_43.json
```

Partitions, epoch traces, and held-subject metrics: [seed 42](calibrate_screen_42.json), [seed 43](calibrate_screen_43.json).
