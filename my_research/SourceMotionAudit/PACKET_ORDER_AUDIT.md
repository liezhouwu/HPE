# Packet-order intervention audit (2026-12-22)

This source-only audit tests whether frozen GraphPose-Fi responds to the arrangement of ten packet slots. A response is not evidence that slots have calibrated physical clock semantics or that human motion is correctly decoded. It uses source-selected seed42 on P3 validation subjects in E01-E03 and never accesses E04.

## Corrected protocol

The first version flattened multiple recordings before single-recording dynamic scoring, so fixed inter-recording offsets were counted as motion. Version 2 keeps `[recording,time,17,3]` for within-recording dynamics and uses the unified evaluator for absolute MPJPE/PA-MPJPE. Controls are identity, reverse, shift3, fixed random permutation, and symmetric packet averaging. Outputs are archived and buffers are checked.

All six regression tests pass: offsets do not create motion; constants have zero dynamics; perfect predictions have 100% skill; flattened dynamic inputs are rejected; packet multisets/layout are preserved; and factor patches reconstruct identity. The complete report is [packet_order_recording_v2_seed42_pathfix.json](packet_order_recording_v2_seed42_pathfix.json), with `complete=true` and `buffers_unchanged=true`.

## Results

| Room | Identity | Reverse | Shift3 | Random | Symmetric | Reverse change |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 185.208 | 191.813 | 189.564 | 190.138 | 188.304 | 48.755 mm |
| E02 | 207.444 | 211.879 | 209.995 | 211.374 | 209.436 | 45.141 mm |
| E03 | 210.277 | 212.033 | 212.126 | 211.650 | 210.237 | 41.224 mm |

Identity absolute dynamic skill is -43.08%, -69.20%, and -78.68%; centroid skill is -31.91%, -73.47%, and -98.28%; articulation skill is -54.62%, -64.72%, and -60.04% for E01-E03. Permutations do not improve dynamics.

## Decision boundary

Supported: the backbone uses packet arrangement; interventions change output by about 41-49 mm and usually worsen MPJPE. Not supported: calibrated physical time interpretation or true human-motion recovery. The interventions are out of distribution, clock semantics are unknown, and identity dynamics remain negative. Stop the premise that the backbone completely ignores order and therefore needs only an explicit order/difference channel. This is not a formal-training candidate. Any future temporal mechanism must first improve within-recording articulation dynamics under original input with full-network controls.

## Reproduction

```powershell
$py='D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe'
& $py -B my_method/SourceMotionAudit/test_packet_order_audit.py
& $py -B -u my_method/SourceMotionAudit/packet_order_audit.py --seed 42 --room all --out my_method/SourceMotionAudit/packet_order_recording_v2_seed42_pathfix.json
```