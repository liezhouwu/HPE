# HPE-Li++ on MMFi P3 Cross-Scene

This reproduction uses the official `DSKNetTransMMFI` clean-input backbone, without SAE. The copied implementation is in `hpe_models/`; its regression head outputs 51 values reshaped to 17 XYZ joints. Training uses absolute-coordinate MSE. The official-format cache provides the 10 CSI packets expected by the MMFi backbone, with no additional crop. Dataset loading, cache reads, source validation split, shot frame selection, and sequence-batch sampling are reused directly from `MetaFi++/my_work/reproduce_metafi_pp.py`.

Source scenes: E01-E03. Target scene: E04. The E04-all setting evaluates S31-S40; zero-label and S31-adapt settings evaluate S32-S40. Source checkpoint selection uses source validation only, and target adaptation reads labels from E04/S31 only. Training and adaptation are opt-in.

```powershell
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --smoke-test
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --config "HPE-Li++/my_work/config.json" --train
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --predict-e04-all
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --predict-zero-label
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --adapt-s31
conda run -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --predict-s31-adapt
```

For serial multi-seed source training with the current `full` config (from `benchmark_research`):

```powershell
conda run --no-capture-output -n pytorch python "HPE-Li++/my_work/reproduce_hpe_li_pp.py" --config "HPE-Li++/my_work/config.json" --train --seeds 42 43 44
```

`--seeds` overrides the config's single `seed` for training only. Each new model and training CSV go to `checkpoints/<source_train_shot>_seed_<seed>/` and the split to `manifests/source_<source_train_shot>_seed_<seed>.json`. Existing outputs at these paths are rejected before training starts; if a run stops, move aside any incomplete output and use `--seeds` with only the unfinished seeds. For prediction or adaptation, explicitly pass the new `best.pt` via `--checkpoint` or `--source-checkpoint`, respectively; the single-seed config still references the legacy paths.

The config points to the shared cache root `../../csi_cache` (`benchmark_research/csi_cache`), which stores official-format CSI in `official_frames_v1/`. Override this root with `--cache-root` if the workspace is moved. Results use the MetaFi++ layout under `results/`: compressed sequence predictions and CSV rows for sequences, subjects, and overall, with MPJPE and PA-MPJPE in millimetres. `source_train_shot` and `adapt_shot` accept `4shot`, `8shot`, `16shot`, `32shot`, `64shot`, or `full`.

The smoke test reads one cached CSI sample, runs a forward pass, validates XYZ shape and finite output, and checks shot sampling and identity metrics. It does not train.

