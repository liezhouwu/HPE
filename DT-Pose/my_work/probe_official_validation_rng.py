"""Check that the no-E04 training loop reproduces validation RNG draws (CPU only)."""
import ast
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

import run_official_p3 as runner


def validation_manifest(feeder, stage, root):
    config = yaml.safe_load((runner.OFFICIAL / f"config/mmfi/{stage}_config.yaml").read_text(encoding="utf-8"))
    config.update(protocol="protocol3", split_to_use="cross_scene_split")
    assert config["data_unit"] == "frame"
    split = feeder.decode_config(config)["val_dataset"]
    # This CSV is unused in the frame branch; all MAT paths are checked by the real feeder.
    with patch.object(feeder.pd, "read_csv", return_value=pd.DataFrame()):
        val = feeder.MMFi_Dataset(config["training_semi"], SimpleNamespace(data_root=root),
                                 config["data_unit"], **split)
    return [(x["scene"], x["subject"], x["action"], x["idx"]) for x in val.data_list], config


def member(path, name):
    return next(n for n in ast.parse(path.read_text(encoding="utf-8-sig")).body
                if isinstance(n, ast.FunctionDef) and n.name == name)


def code(node):
    return compile(ast.Module(body=[node], type_ignores=[]), "<validation_rng_probe>", "exec")


def main():
    torch.set_num_threads(1)
    local = json.loads((runner.HERE / "official_p3.json").read_text(encoding="utf-8-sig"))
    feeder = runner.load_reference("dtpose_feeder", "feeder/mmfi.py")
    model_file = runner.OFFICIAL / "model/model.py"
    env = {"np": np}
    exec(code(member(model_file, "random_indexes")), env)
    official_mask = env["random_indexes"]
    fit = member(runner.HERE / "run_official_p3.py", "fit")
    surrogate = code(next(n for n in ast.walk(fit) if isinstance(n, ast.If)
                          and "random_(generator=generator)" in ast.unparse(n)))
    expected = [("E04", f"S{s}", a, i) for s in range(31, 41) for a in runner.dt.ALL_ACTIONS
                for i in range(runner.dt.FRAMES_PER_SEQUENCE)]
    for stage in ("pretrain", "pose"):
        keys, config = validation_manifest(feeder, stage, local["dataset_root"])
        assert keys == expected
        pairs = stage == "pretrain"
        batch_size = config["validation_loader"]["batch_size"] if pairs else config["batch_size"]
        epoch = 50 if pairs else 1
        ref_torch = torch.Generator().manual_seed(local["init_rand_seed"])
        local_torch = ref_torch.clone_state()
        np.random.seed(local["seed"])
        # Validate the official sequential loader's shared-generator draw, without loading CSI or labels.
        with patch.object(feeder, "DataLoader", side_effect=lambda *a, **kw: DataLoader(
                *a, **{**kw, "num_workers": 0})), np.errstate(all="raise"):
            batches = feeder.make_dataloader(range(len(keys)), is_training=False, generator=ref_torch,
                                             batch_size=batch_size, collate_fn_padd=len)
            validated = 0
            for n in batches:
                validated += n
                if pairs:
                    for _ in range(n):
                        official_mask(285)
        assert validated == len(keys)
        ref_np = np.random.get_state()
        np.random.seed(local["seed"])
        exec(surrogate, dict(torch=torch, np=np, dt=runner.dt, generator=local_torch, epoch=epoch,
                             pairs=pairs, smoke_batches=0))
        actual_np = np.random.get_state()
        np.testing.assert_array_equal(ref_np[1], actual_np[1])
        assert ref_np[0] == actual_np[0] and ref_np[2:] == actual_np[2:]
        assert torch.equal(ref_torch.get_state(), local_torch.get_state())
        print(f"VALIDATION_RNG_PARITY stage={stage} frames={validated} batches={len(batches)} "
              f"numpy_masks={validated if pairs else 0} numpy_equal=True torch_equal=True")


if __name__ == "__main__":
    main()
