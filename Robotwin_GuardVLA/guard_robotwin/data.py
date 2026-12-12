"""Official legacy RoboTwin HDF5 -> original OpenVLA batch transform.

Labels follow the official builder exactly: image[t], qpos[t] -> qpos[t+1].
Only full action chunks are sampled, so no padded target enters the original L1.
"""
import argparse
import bisect
import importlib.util
from pathlib import Path
import random

import numpy as np
from PIL import Image

from .common import config, digest, file_hash, read_json, write_json


def decoder(c):
    mode = c["image_decoder"]
    if mode == "official":
        path = c.get("official_decoder")
        if path:
            spec = importlib.util.spec_from_file_location("guard_official_codec", path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m.decode_image_bit
        try:
            from XPolicyLab.utils.process_data import decode_image_bit
        except ImportError as e:
            raise RuntimeError("Set official_decoder to RoboTwin main data/decode_image_bit.py (kept outside pinned checkout), or install XPolicyLab") from e
        return decode_image_bit
    if mode == "standard_rgb":
        from io import BytesIO
        return lambda b: np.asarray(Image.open(BytesIO(bytes(b))).convert("RGB"))
    if mode == "legacy_bgr":
        import cv2
        return lambda b: cv2.imdecode(np.frombuffer(bytes(b), np.uint8), cv2.IMREAD_COLOR)
    raise ValueError(f"Unknown image_decoder {mode}")


def rgb_frame(value, decode, size):
    # Already decoded arrays are RGB under the documented source contract.
    image = value if isinstance(value, np.ndarray) and value.ndim == 3 else decode(value)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Camera decoder must return uint8 HWC RGB")
    return np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.BICUBIC))


def normalize(x, stats):
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    return np.clip(2 * (x - low) / (high - low + 1e-8) - 1, -1, 1).astype(np.float32)


def denormalize(x, stats):
    return (0.5 * (x + 1) * (np.asarray(stats["max"]) - stats["min"] + 1e-8) + stats["min"]).astype(np.float32)


def statistics(arrays):
    # Single-task demonstrations are small; only 14D vectors, never images, enter RAM.
    x = np.concatenate(arrays).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite joint values")
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "q01": np.quantile(x, .01, axis=0).tolist(),
            "q99": np.quantile(x, .99, axis=0).tolist(), "mask": [True] * 14}


def prepare(c, raw, instructions, output):
    import h5py
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    decode = decoder(c)
    files = sorted(Path(raw).resolve().glob("episode*.hdf5"))
    if len(files) < 2:
        raise ValueError("Need at least two successful expert episodes for disjoint train/val")
    records, states, actions = [], {}, {}
    for path in files:
        # Keep original episode identity after shuffling; never renumber instructions.
        suffix = path.stem.removeprefix("episode").lstrip("_")
        candidates = [Path(instructions) / (path.stem + ".json"),
                      Path(instructions) / f"episode{int(suffix)}.json",
                      Path(instructions) / f"episode_{int(suffix)}.json"]
        inst_path = next((p for p in candidates if p.exists()), None)
        if inst_path is None:
            raise FileNotFoundError(f"Missing instructions for {path.name}")
        seen = read_json(inst_path).get("seen", [])
        if not seen or not all(isinstance(x, str) and x.strip() for x in seen):
            raise ValueError(f"Missing non-empty seen instructions: {inst_path}")
        with h5py.File(path) as f:
            q = np.asarray(f["joint_action/vector"], dtype=np.float32)
            if q.ndim != 2 or q.shape[1] != 14 or len(q) <= c["action_chunk"] or not np.isfinite(q).all():
                raise ValueError(f"Bad vector shape/range or episode shorter than a full chunk: {path}: {q.shape}")
            for camera in c["cameras"]:
                ds = f[f"observation/{camera}/rgb"]
                if len(ds) != len(q):
                    raise ValueError(f"Image/state timestamp count mismatch: {path} / {camera}")
                for index in (0, len(q) - 1):
                    rgb_frame(ds[index], decode, c["image_size"])
            if np.any(q[:, [6, 13]] < -1e-5) or np.any(q[:, [6, 13]] > 1 + 1e-5):
                raise ValueError(f"Unexpected gripper encoding outside [0,1]: {path}")
        key = path.name
        states[key], actions[key] = q[:-1], q[1:]
        records.append({"id": key, "path": str(path), "sha256": file_hash(path),
                        "frames": len(q), "instructions": seen, "instruction_sha256": file_hash(inst_path)})
    random.Random(c["split_seed"]).shuffle(records)
    n_val = max(1, round(len(records) * c["val_fraction"]))
    n_val = min(n_val, len(records) - 1)
    split = {"train": records[n_val:], "val": records[:n_val]}
    stats = {"action": statistics([actions[r["id"]] for r in split["train"]]),
             "proprio": statistics([states[r["id"]] for r in split["train"]])}
    contract = {k: c[k] for k in ("task", "task_config", "robotwin_commit", "embodiment", "cameras",
                                 "action_representation", "action_chunk", "image_size", "image_decoder",
                                 "normalization", "split_seed", "val_fraction", "control_frequency_hz", "data_provenance")}
    if c.get("official_decoder"):
        contract["decoder_sha256"] = file_hash(c["official_decoder"])
    manifest = {"schema_version": 1, "contract": contract, "splits": split, "statistics": stats,
                "successful_expert_assumption": "Only supply success-only expert trajectories; provenance must be verified on server"}
    manifest["dataset_id"] = digest(manifest)
    write_json(output / "manifest.json", manifest)
    write_json(output / "dataset_statistics.json", {"robotwin_place_empty_cup": stats})
    return manifest


class RawDataset:
    """Map-style Dataset compatible with the repository's existing collator."""
    def __init__(self, manifest_path, c, transform=None, split="train", verify=True):
        self.manifest = read_json(manifest_path)
        expected_id = self.manifest["dataset_id"]
        if digest({k: v for k, v in self.manifest.items() if k != "dataset_id"}) != expected_id:
            raise ValueError("Manifest was changed after preparation")
        self.c, self.transform = c, transform
        for k, value in self.manifest["contract"].items():
            if k in c and c[k] != value:
                raise ValueError(f"Data/config mismatch: {k}")
        if "decoder_sha256" in self.manifest["contract"]:
            if file_hash(c["official_decoder"]) != self.manifest["contract"]["decoder_sha256"]:
                raise ValueError("Official decoder changed")
        self.records = self.manifest["splits"][split]
        self.decode = decoder(c)
        self.ends = np.cumsum([r["frames"] - c["action_chunk"] for r in self.records]).tolist()
        if verify:
            for r in self.records:
                if file_hash(r["path"]) != r["sha256"]:
                    raise ValueError(f"Raw episode changed: {r['path']}")

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["decode"] = None
        return state

    def raw(self, index):
        import h5py
        if self.decode is None:
            self.decode = decoder(self.c)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect.bisect_right(self.ends, index)
        t = index - (self.ends[ep - 1] if ep else 0)
        r, k = self.records[ep], self.c["action_chunk"]
        stats = self.manifest["statistics"]
        with h5py.File(r["path"]) as f:
            q = f["joint_action/vector"]
            obs = {name: rgb_frame(f[f"observation/{camera}/rgb"][t], self.decode, self.c["image_size"])[None]
                   for name, camera in zip(("image_primary", "image_left_wrist", "image_right_wrist"), self.c["cameras"])}
            obs["proprio"] = normalize(q[t:t+1], stats["proprio"])
            target = normalize(q[t+1:t+1+k], stats["action"])
        return {"dataset_name": b"robotwin_place_empty_cup", "observation": obs, "action": target,
                "task": {"language_instruction": r["instructions"][0].encode()},
                "action_mask": np.ones((k, 14), dtype=bool), "time_index": t,
                "action_time_indices": np.arange(t + 1, t + k + 1), "episode_id": r["id"]}

    def __getitem__(self, index):
        draw_seed = None
        if isinstance(index, tuple):
            index, draw_seed = index
        if draw_seed is not None:
            random.seed(draw_seed)
            np.random.seed(draw_seed % (2**32))
        batch = self.raw(index)
        batch["_draw_seed"] = draw_seed
        if self.transform and self.c.get("image_aug"):
            from .augmentation import augment
            batch = augment(batch, draw_seed if draw_seed is not None else random.randrange(2**30))
        return self.transform(batch) if self.transform else batch


def make_transform(c, processor, group):
    from .common import group_mode
    from prismatic.vla.datasets.datasets import RLDSBatchTransform
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    mode = group_mode(c, group)
    transform = RLDSBatchTransform(ActionTokenizer(processor.tokenizer), processor.tokenizer,
                                   processor.image_processor.apply_transform, PurePromptBuilder,
                                   use_wrist_image=True, use_proprio=True, use_watermark=False)
    if mode != "none":
        from .watermark import embedder
        transform.watermark_embedder = embedder(c, mode)
        transform.use_watermark = True
    return transform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--instructions", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    m = prepare(config(a.config), a.raw, a.instructions, a.output)
    print({"dataset_id": m["dataset_id"], "train_episodes": len(m["splits"]["train"]),
           "val_episodes": len(m["splits"]["val"])})


if __name__ == "__main__":
    main()
