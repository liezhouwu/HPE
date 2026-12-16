# MetaFi++ on MMFi P3 Cross-Scene

Uses WiFi CSI amplitude only. Source is E01-E03; the ordered action set is A01-A27; ground truth and predictions use MMFi XYZ coordinates and 297 frames per sequence.

The shared official-format CSI cache is stored in `csi_cache/official_frames_v1` and can be rebuilt with `python -m csi_cache.build_cache`. Cache arrays are stored as `[297,1,3,114,10]` per action and exposed by the shared cache API as `[297,3,114,10]`.

The source-validation subject split is deterministic by seed (default 44; 24/6 subjects at an 80/20 ratio) and is written to `manifests/source_seed_<seed>.json`. E04 labels are never used for source checkpoint selection. The only target labels used for adaptation are E04/S31.

```powershell
python -m csi_cache.build_cache
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --smoke-test
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --train
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --predict-e04-all
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --predict-zero-label
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --adapt-s31
conda run -n pytorch python "MetaFi++/my_work/reproduce_metafi_pp.py" --predict-s31-adapt
```

Training and adaptation are opt-in; the smoke test does not train. Predictions are evaluated only through `evaluate/mmfi_evaluation.py`; each run writes a compressed prediction archive and CSV rows for each sequence, each subject, and overall. To switch seeds, update `seed`, `checkpoint`, `source_checkpoint`, and `adapt_checkpoint` together in `config.json`. Each seed gets its own fixed split manifest and checkpoint directory.

No author-provided MMFi P3 checkpoint was present in the supplied folders, so validation of absolute MPJPE against an author checkpoint remains pending. The official repository is retained as the source reference; adapted model code lives under `my_work/models`.

