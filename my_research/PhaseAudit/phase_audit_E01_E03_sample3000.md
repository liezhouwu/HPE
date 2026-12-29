# Raw CSIphase physical audit (E01-E03)

The audit uses only raw wifi-csi/frame*.mat files from E01-E03. Each statistic is computed within the original ten-packet frame; no recording-level mean, temporal context, E04 data, or model training is used.

## Summary

| Room | Audited files | Phase range | Nonfinite phase | Outside [-pi,pi] |
|---|---:|---:|---:|---:|
| E01 | 3000 | [-3.139136, 3.141593] | 0 | 0 |
| E02 | 3000 | [-3.138919, 3.141593] | 0 | 0 |
| E03 | 3000 | [-3.139640, 3.141593] | 0 | 0 |

Circular standard deviation is in radians and is computed over the ten packets for each link/subcarrier.

| Room | Raw phase median / p90 (rad) | dphi12 median / p90 | dphi23 median / p90 | dphi13 median / p90 |
|---|---:|---:|---:|---:|
| E01 | 1.6347 / 2.1539 | 0.0848 / 0.3132 | 0.1295 / 0.4111 | 0.1457 / 0.3918 |
| E02 | 1.6917 / 2.1801 | 0.1201 / 0.3440 | 0.1197 / 0.3397 | 0.1401 / 0.3619 |
| E03 | 1.5395 / 2.0781 | 0.1337 / 0.3816 | 0.0852 / 0.2799 | 0.1270 / 0.3023 |

Interpretation gate: a useful shared-clock phase representation should show materially lower packet dispersion after taking inter-antenna phase differences. This audit alone does not establish cross-room pose transfer; it only decides whether the phase input is physically stable enough for the next controlled comparison.
