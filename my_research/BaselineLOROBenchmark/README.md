# E01–E03 WiFi CSI LORO benchmark

Only models with three validated formal predictions enter the comparison.
Each result is in mm. All folds share the same 50 original frame indices and native 17-joint order.

| model | E01 | E02 | E03 |
|---|---|---|---|
| MetaFi++ | completed | completed | completed |
| HPE-Li++ | completed | completed | completed |
| GraphPose-Fi | completed | completed | completed |
| DT-Pose | completed | completed | completed |
| X-Fi | completed | completed | completed |

## overall

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 223.846 | 180.410 | 112.603 | 98.480 |
| const_root_const_rel | native_abs | 227.957 | 183.267 | 115.357 | 102.716 |
| MetaFi++ | native_abs | 233.029 | 185.557 | 124.114 | 106.692 |
| HPE-Li++ | native_abs | 243.901 | 199.383 | 119.828 | 103.672 |
| GraphPose-Fi | native_abs | 262.413 | 216.849 | 133.024 | 113.198 |
| DT-Pose | native_abs | 247.618 | 203.269 | 136.550 | 114.194 |
| X-Fi | native_abs | 230.980 | 180.064 | 125.363 | 107.289 |

## large_18

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 239.098 | 198.812 | 121.455 | 97.036 |
| const_root_const_rel | native_abs | 243.743 | 202.442 | 124.859 | 101.248 |
| MetaFi++ | native_abs | 248.779 | 204.643 | 131.888 | 105.868 |
| HPE-Li++ | native_abs | 259.286 | 218.121 | 128.545 | 103.095 |
| GraphPose-Fi | native_abs | 278.210 | 236.369 | 139.978 | 111.553 |
| DT-Pose | native_abs | 262.631 | 222.459 | 143.214 | 112.312 |
| X-Fi | native_abs | 248.530 | 201.270 | 132.944 | 106.163 |

## static_root_9

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 193.341 | 143.606 | 94.899 | 101.368 |
| const_root_const_rel | native_abs | 196.385 | 144.917 | 96.353 | 105.652 |
| MetaFi++ | native_abs | 201.529 | 147.385 | 108.564 | 108.342 |
| HPE-Li++ | native_abs | 213.133 | 161.908 | 102.393 | 104.824 |
| GraphPose-Fi | native_abs | 230.820 | 177.807 | 119.117 | 116.487 |
| DT-Pose | native_abs | 217.590 | 164.890 | 123.221 | 117.958 |
| X-Fi | native_abs | 195.879 | 137.654 | 110.200 | 109.540 |

## E01

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 216.833 | 171.465 | 112.518 | 98.557 |
| const_root_const_rel | native_abs | 222.485 | 175.598 | 116.283 | 103.856 |
| MetaFi++ | native_abs | 235.068 | 184.305 | 126.008 | 108.985 |
| HPE-Li++ | native_abs | 264.558 | 223.953 | 118.482 | 104.362 |
| GraphPose-Fi | native_abs | 265.634 | 219.821 | 130.292 | 110.821 |
| DT-Pose | native_abs | 257.487 | 211.185 | 145.400 | 119.562 |
| X-Fi | native_abs | 216.328 | 170.042 | 119.495 | 103.804 |

## E02

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 210.987 | 164.678 | 113.425 | 97.972 |
| const_root_const_rel | native_abs | 213.242 | 165.161 | 115.554 | 101.717 |
| MetaFi++ | native_abs | 214.244 | 164.534 | 123.645 | 105.525 |
| HPE-Li++ | native_abs | 215.207 | 164.799 | 123.758 | 104.600 |
| GraphPose-Fi | native_abs | 251.550 | 204.468 | 138.176 | 116.590 |
| DT-Pose | native_abs | 237.146 | 192.928 | 130.479 | 108.821 |
| X-Fi | native_abs | 231.632 | 171.924 | 136.724 | 114.340 |

## E03

| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| ours_frozen | native_abs | 243.718 | 205.087 | 111.867 | 98.911 |
| const_root_const_rel | native_abs | 248.145 | 209.042 | 114.234 | 102.574 |
| MetaFi++ | native_abs | 249.774 | 207.831 | 122.688 | 105.567 |
| HPE-Li++ | native_abs | 251.939 | 209.398 | 117.244 | 102.053 |
| GraphPose-Fi | native_abs | 270.056 | 226.257 | 130.605 | 112.182 |
| DT-Pose | native_abs | 248.219 | 205.695 | 133.770 | 114.200 |
| X-Fi | native_abs | 244.979 | 198.228 | 119.870 | 103.722 |

## Paired comparisons (30 subjects; one joint Holm correction)

| comparison | endpoint | mean difference (mm) | p | Holm p |
|---|---|---:|---:|---:|
| ours_frozen vs metafipp | abs_mpjpe_mm | -9.183 | 0.00010 | 0.00400 |
| ours_frozen vs metafipp | root_err_mm | -5.147 | 0.00360 | 0.02800 |
| ours_frozen vs metafipp | rel_mpjpe_mm | -11.510 | 0.00010 | 0.00400 |
| ours_frozen vs metafipp | pa_mpjpe_mm | -8.212 | 0.00010 | 0.00400 |
| metafipp vs const_root_const_rel | abs_mpjpe_mm | 5.072 | 0.00200 | 0.01800 |
| metafipp vs const_root_const_rel | root_err_mm | 2.290 | 0.07629 | 0.30517 |
| metafipp vs const_root_const_rel | rel_mpjpe_mm | 8.757 | 0.00010 | 0.00400 |
| metafipp vs const_root_const_rel | pa_mpjpe_mm | 3.977 | 0.00010 | 0.00400 |
| ours_frozen vs hpeli | abs_mpjpe_mm | -20.055 | 0.00010 | 0.00400 |
| ours_frozen vs hpeli | root_err_mm | -18.973 | 0.00110 | 0.01100 |
| ours_frozen vs hpeli | rel_mpjpe_mm | -7.225 | 0.00010 | 0.00400 |
| ours_frozen vs hpeli | pa_mpjpe_mm | -5.191 | 0.00010 | 0.00400 |
| hpeli vs const_root_const_rel | abs_mpjpe_mm | 15.944 | 0.00060 | 0.00720 |
| hpeli vs const_root_const_rel | root_err_mm | 16.116 | 0.00350 | 0.02800 |
| hpeli vs const_root_const_rel | rel_mpjpe_mm | 4.471 | 0.00010 | 0.00400 |
| hpeli vs const_root_const_rel | pa_mpjpe_mm | 0.956 | 0.00880 | 0.05279 |
| ours_frozen vs graphposefi | abs_mpjpe_mm | -38.568 | 0.00010 | 0.00400 |
| ours_frozen vs graphposefi | root_err_mm | -36.439 | 0.00010 | 0.00400 |
| ours_frozen vs graphposefi | rel_mpjpe_mm | -20.421 | 0.00010 | 0.00400 |
| ours_frozen vs graphposefi | pa_mpjpe_mm | -14.718 | 0.00010 | 0.00400 |
| graphposefi vs const_root_const_rel | abs_mpjpe_mm | 34.456 | 0.00010 | 0.00400 |
| graphposefi vs const_root_const_rel | root_err_mm | 33.582 | 0.00010 | 0.00400 |
| graphposefi vs const_root_const_rel | rel_mpjpe_mm | 17.667 | 0.00010 | 0.00400 |
| graphposefi vs const_root_const_rel | pa_mpjpe_mm | 10.482 | 0.00010 | 0.00400 |
| ours_frozen vs dtpose | abs_mpjpe_mm | -23.772 | 0.00010 | 0.00400 |
| ours_frozen vs dtpose | root_err_mm | -22.859 | 0.00030 | 0.00450 |
| ours_frozen vs dtpose | rel_mpjpe_mm | -23.946 | 0.00010 | 0.00400 |
| ours_frozen vs dtpose | pa_mpjpe_mm | -15.714 | 0.00010 | 0.00400 |
| dtpose vs const_root_const_rel | abs_mpjpe_mm | 19.661 | 0.00030 | 0.00450 |
| dtpose vs const_root_const_rel | root_err_mm | 20.002 | 0.00100 | 0.01100 |
| dtpose vs const_root_const_rel | rel_mpjpe_mm | 21.193 | 0.00010 | 0.00400 |
| dtpose vs const_root_const_rel | pa_mpjpe_mm | 11.479 | 0.00010 | 0.00400 |
| ours_frozen vs xfi | abs_mpjpe_mm | -7.134 | 0.01730 | 0.08649 |
| ours_frozen vs xfi | root_err_mm | 0.346 | 0.91421 | 0.92571 |
| ours_frozen vs xfi | rel_mpjpe_mm | -12.760 | 0.00010 | 0.00400 |
| ours_frozen vs xfi | pa_mpjpe_mm | -8.808 | 0.00010 | 0.00400 |
| xfi vs const_root_const_rel | abs_mpjpe_mm | 3.023 | 0.30857 | 0.92571 |
| xfi vs const_root_const_rel | root_err_mm | -3.203 | 0.32557 | 0.92571 |
| xfi vs const_root_const_rel | rel_mpjpe_mm | 10.006 | 0.00010 | 0.00400 |
| xfi vs const_root_const_rel | pa_mpjpe_mm | 4.573 | 0.00030 | 0.00450 |
