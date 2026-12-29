# Oracle root-prior lower bound (E01-E03)

This diagnostic uses only MM-Fi P3 source rooms E01-E03, all 27 actions and all 297 frames. For each leave-one-room fold, assume the root-relative pose is exact and replace the true root with a fixed prior. The resulting absolute error is exactly the Euclidean error of that root prior, repeated for every joint.

## Strict zero-label fold protocol

The prior is the mean root over the two non-held source rooms and is estimated without held-room labels.

| Held room | Fit rooms | Source-mean root prior MPJPE (mm) |
|---|---|---:|
| E01 | E02+E03 | 176.483 |
| E02 | E01+E03 | 165.809 |
| E03 | E01+E02 | 206.493 |
| Equal-weight mean | — | **182.928** |

This is the strict oracle bound for the requested setting: perfect relative pose, but no per-frame or target-room root information. Any zero-label architecture whose only missing factor is the root must remain above this number under the same fold protocol.

## Other fixed-prior references

- A fixed origin `(0,0,0)` gives 3131.469, 3141.502, and 3142.286 mm; equal-weight mean **3138.419 mm**. This is only a sanity reference and is not a sensible CSI deployment prior because the dataset root coordinate is around z=3.1 m.
- A pooled mean root over all three rooms gives 159.952, 164.222, and 194.310 mm; equal-weight mean **172.828 mm**. It is lower because it uses held-room labels to construct the prior, so it is not a strict zero-label result. It is included only to quantify sensitivity to a global fixed prior.

Machine-readable details and the reproducible calculation are in `oracle_root_lower_bound_E01_E03.json` and `oracle_root_lower_bound.py`.