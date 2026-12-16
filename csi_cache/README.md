# Shared MMFi CSI cache

Build or resume the official-format cache from the dataset path and settings in `config.json`:

```powershell
python -m csi_cache.build_cache
```

The builder reads each action's 297 frame files, preferring `.npy` when all 297 exist and otherwise reading `.mat` `CSIamp`. It reproduces the official frame-wise processing: fill missing values separately for each of the ten packets using that packet's valid CSI values, then min-max normalize the frame.

Cache files are written to `official_frames_v1/<scene>/<subject>/<action>.npy`. Each file has shape `[297,1,3,114,10]` and float32 by default. Use `load_cached_action(cache_root, scene, subject, action)` from `csi_cache`; it returns `[297,3,114,10]`, leaving model-specific dimensions to each method. The cache root is `benchmark_research/csi_cache`.

The builder is resumable: valid existing files are skipped; missing or invalid files are rebuilt. To change data type or dataset root, edit `config.json`.
