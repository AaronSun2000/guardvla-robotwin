"""Optional standard RLDS/TFDS export of official raw HDF5 (no private format)."""
import argparse
from pathlib import Path

from .common import config, read_json


def export(c, manifest_path, output):
    import h5py
    import numpy as np
    import tensorflow_datasets as tfds
    from .data import RawDataset, decoder, rgb_frame
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Verify raw hashes and configuration once before exporting.
    for split in ("train", "val"):
        RawDataset(manifest_path, c, split=split)
    m = read_json(manifest_path)
    decode = decoder(c)
    size = c["image_size"]

    class RobotwinPlaceEmptyCup(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")

        def _info(self):
            observation = {k: tfds.features.Image(shape=(size, size, 3), encoding_format="png")
                           for k in ("image", "left_wrist_image", "right_wrist_image")}
            observation["state"] = tfds.features.Tensor(shape=(14,), dtype=np.float32)
            return self.dataset_info_from_configs(features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({"observation": observation,
                    "action": tfds.features.Tensor(shape=(14,), dtype=np.float32),
                    "language_instruction": tfds.features.Text(),
                    "reward": np.float32, "discount": np.float32,
                    "is_first": np.bool_, "is_last": np.bool_, "is_terminal": np.bool_}),
                "episode_metadata": {"file_path": tfds.features.Text()}}))

        def _split_generators(self, dl_manager):
            return {name: self._generate_examples(records) for name, records in m["splits"].items()}

        def _generate_examples(self, records):
            for record in records:
                with h5py.File(record["path"]) as f:
                    q = np.asarray(f["joint_action/vector"], dtype=np.float32)
                    steps = []
                    for t in range(len(q) - 1):
                        obs = {name: rgb_frame(f[f"observation/{camera}/rgb"][t], decode, size)
                               for name, camera in zip(("image", "left_wrist_image", "right_wrist_image"), c["cameras"])}
                        obs["state"] = q[t]
                        last = t == len(q) - 2
                        steps.append({"observation": obs, "action": q[t + 1],
                                      "language_instruction": record["instructions"][0],
                                      "reward": np.float32(last), "discount": np.float32(1),
                                      "is_first": t == 0, "is_last": last, "is_terminal": last})
                yield record["id"], {"steps": steps, "episode_metadata": {"file_path": record["path"]}}

    builder = RobotwinPlaceEmptyCup(data_dir=str(output))
    builder.download_and_prepare()
    print(builder.data_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True); p.add_argument("--manifest", required=True); p.add_argument("--output", required=True)
    a = p.parse_args()
    export(config(a.config), a.manifest, a.output)


if __name__ == "__main__":
    main()
