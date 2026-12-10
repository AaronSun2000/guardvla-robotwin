"""Real dependency/data checks. GPU SFT and simulation use their actual entrypoints."""
import argparse
import json
from pathlib import Path

from .common import config, dependency_report, write_json


def data_check(c, manifest, output):
    import numpy as np
    from PIL import Image
    from .data import RawDataset, denormalize, normalize
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    dataset = RawDataset(manifest, c)
    sample = dataset.raw(len(dataset) // 2)
    action = sample["action"]
    assert action.shape == (c["action_chunk"], 14)
    assert action.dtype == np.float32 and np.isfinite(action).all()
    assert action.min() >= -1 and action.max() <= 1
    assert sample["observation"]["proprio"].shape == (1, 14)
    assert sample["action_time_indices"][0] == sample["time_index"] + 1
    assert sample["action_mask"].all()
    stats = dataset.manifest["statistics"]["action"]
    assert np.allclose(normalize(denormalize(action, stats), stats), action, atol=2e-5)
    images = [sample["observation"][k][0] for k in ("image_primary", "image_left_wrist", "image_right_wrist")]
    Image.fromarray(np.concatenate(images, axis=1)).save(output / "cameras_head_left_right.png")
    report = {"check": "real HDF5 data only, no SFT/simulator claim", "dataset_id": dataset.manifest["dataset_id"],
              "train_samples": len(dataset), "action_shape": list(action.shape), "action_dtype": str(action.dtype),
              "normalized_action_range": [float(action.min()), float(action.max())],
              "episode_id": sample["episode_id"], "observation_index": sample["time_index"],
              "action_indices": sample["action_time_indices"].tolist()}
    write_json(output / "data_check.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["environment", "data"], required=True)
    p.add_argument("--config"); p.add_argument("--manifest"); p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.mode == "environment":
        result = dependency_report()
        write_json(a.output, result)
        print(json.dumps(result, indent=2))
    else:
        if not a.config or not a.manifest:
            p.error("--config and --manifest required for data mode")
        data_check(config(a.config), a.manifest, a.output)


if __name__ == "__main__":
    main()
