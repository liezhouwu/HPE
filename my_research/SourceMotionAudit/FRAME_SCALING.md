# Information discarded by framewise normalization

For the imputed CSI frame, min-max scaling loses two scalars: its minimum and its amplitude range. Test whether making these scalars explicitly available to the signed-motion encoder improves recovery. This tests access to omitted information, not whether a different raw front end could recover it more effectively. The raw files are read only for the same sampled source frames, and their reconstructed normalized values are checked against the cache. All normalized input tensors use the same cache.

Use the exact prior seeds 42/43, E02 holdout, 4 training subjects, 72 frames per training clip, and 20 epochs, with matched initialization and data order. All arms have the same encoder and metadata decoder. Metadata is zero, correctly paired, or shifted by one third of a clip within each partition. Shifting jointly preserves the two scalars' distribution and each clip's statistics, but can retain accidental phase alignment. Standardize using only training frames, and clip at 12 training standard deviations. The encoder sees one frame at inference; the shuffled arm, per-clip residual target, and prediction centering are strictly offline diagnostics. No E04 inputs.

Require at least 5% net dynamic skill and a 5-point gain over both controls in each seed at a given tier (fit, interleaved, seen-room new person, held room), and positive alignment. Advance a scale-based architecture only if evidence survives new people and held-room scoring. This test does not address absolute position and cannot nominate a formal candidate.

## Results

Dynamic skill (% reduction in squared dynamic error versus constant):

| Seed | Input | Fit | Interleaved | New people in fit rooms | Held E02 |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Normalized | +0.697 | +0.609 | -0.109 | -0.022 |
| 42 | Aligned scale | +0.795 | +0.658 | -0.278 | -0.179 |
| 42 | Shifted scale | +0.667 | +0.537 | -0.294 | -0.100 |
| 43 | Normalized | +0.912 | +0.686 | -0.107 | +0.008 |
| 43 | Aligned scale | +0.794 | +0.593 | -0.204 | -0.151 |
| 43 | Shifted scale | +0.869 | +0.630 | -0.221 | -0.168 |

The maximum reconstructed-normalized versus cached discrepancy was about 0.000244 in each partition. The aligned metadata arm is worse than the normalized arm on new people and held E02 in both seeds; it does not pass any tier. Restoring these two statistics through the decoder does not explain or resolve the weak signed-motion fit. This comparison does not rule out a different front end jointly modeling raw scales and spectral structure, or usefulness for absolute position. Do not advance this arm or tune more variants of the scale readout on the same split. Both seeds share the same held room; no E04 data were accessed.

Artifacts: [seed 42](frame_scaling_E02_42.json), [seed 43](frame_scaling_E02_43.json).

```powershell
python -B my_method/SourceMotionAudit/audit_frame_scaling.py --seed 42 --out my_method/SourceMotionAudit/frame_scaling_E02_42.json
python -B my_method/SourceMotionAudit/audit_frame_scaling.py --seed 43 --out my_method/SourceMotionAudit/frame_scaling_E02_43.json
```
