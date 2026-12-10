"""CPU-only contract tests with synthetic data; NOT real VLA/SAPIEN smoke tests."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .common import ROOT, config, digest, group_mode, read_json, source_symbols, write_json
from .data import RawDataset, denormalize, normalize, prepare
from .evaluate import metric


class DataContracts(unittest.TestCase):
    def setUp(self):
        import h5py
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw = self.root / "raw"; self.raw.mkdir()
        self.inst = self.root / "instructions"; self.inst.mkdir()
        self.c = config(ROOT / "configs/smoke.json")
        self.c.update(action_chunk=3, open_loop_steps=3, image_size=8, image_decoder="standard_rgb")
        self.q = {}
        # Distinct, shuffled episode IDs catch instruction/trajectory misassociation.
        for ep in (2, 17, 91):
            name = f"episode{ep}"
            q = np.arange(9 * 14, dtype=np.float32).reshape(9, 14) / 100 + ep
            q[:, [6, 13]] = .25
            self.q[name + ".hdf5"] = q
            with h5py.File(self.raw / (name + ".hdf5"), "w") as f:
                f["joint_action/vector"] = q
                for i, camera in enumerate(self.c["cameras"]):
                    pixels = np.full((9, 8, 8, 3), i * 50, dtype=np.uint8)
                    f[f"observation/{camera}/rgb"] = pixels
            write_json(self.inst / (name + ".json"), {"seen": [f"instruction for {ep}"]})

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        m = prepare(self.c, self.raw, self.inst, self.root / "prepared")
        return m, RawDataset(self.root / "prepared/manifest.json", self.c)

    def test_alignment_and_camera_order(self):
        m, dataset = self.build()
        sample = dataset.raw(0)
        q = self.q[sample["episode_id"]]
        decoded = denormalize(sample["action"], m["statistics"]["action"])
        np.testing.assert_allclose(decoded, q[1:4], atol=2e-5)
        self.assertEqual(sample["observation"]["proprio"].shape, (1, 14))
        self.assertEqual(sample["action_time_indices"].tolist(), [1, 2, 3])
        self.assertEqual([sample["observation"][k][0, 0, 0, 0] for k in
                          ("image_primary", "image_left_wrist", "image_right_wrist")], [0, 50, 100])
        ep = int(sample["episode_id"].replace("episode", "").split(".")[0])
        self.assertEqual(sample["task"]["language_instruction"], f"instruction for {ep}".encode())

    def test_split_and_train_only_statistics(self):
        m, dataset = self.build()
        train = {r["id"] for r in m["splits"]["train"]}
        val = {r["id"] for r in m["splits"]["val"]}
        self.assertFalse(train & val)
        truth = np.concatenate([self.q[k][1:] for k in train])
        np.testing.assert_allclose(m["statistics"]["action"]["max"], truth.max(0))
        self.assertEqual(len(dataset), 2 * (9 - 3))
        # Last start of first episode still ends at its own last valid frame.
        self.assertEqual(dataset.raw(5)["action_time_indices"].tolist(), [6, 7, 8])
        self.assertNotEqual(dataset.raw(5)["episode_id"], dataset.raw(6)["episode_id"])

    def test_zero_validation_rounding(self):
        self.c["val_fraction"] = .00001
        m, _ = self.build()
        self.assertEqual(len(m["splits"]["val"]), 1)
        self.assertTrue(m["splits"]["train"])

    def test_no_overwrite(self):
        self.build()
        with self.assertRaises(FileExistsError):
            prepare(self.c, self.raw, self.inst, self.root / "prepared")

    def test_tampered_raw_data_rejected(self):
        import h5py
        m, _ = self.build()
        with h5py.File(m["splits"]["train"][0]["path"], "a") as f:
            f["joint_action/vector"][0, 0] += 1
        with self.assertRaises(ValueError):
            RawDataset(self.root / "prepared/manifest.json", self.c)

    def test_mismatched_camera_count_rejected(self):
        import h5py
        with h5py.File(self.raw / "episode2.hdf5", "a") as f:
            del f["observation/head_camera/rgb"]
            f["observation/head_camera/rgb"] = np.zeros((8, 8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.build()

    def test_config_contract_rejected(self):
        _, _ = self.build()
        self.c["action_chunk"] = 4
        with self.assertRaises(ValueError):
            RawDataset(self.root / "prepared/manifest.json", self.c)


class AlgorithmContracts(unittest.TestCase):
    def test_other_uses_original_63_key_set(self):
        c = config(ROOT / "configs/smoke.json")
        self.assertEqual(group_mode(c, "Other"), "random")
        ns = source_symbols("prismatic/vla/watermark.py", ["RandomWatermarkEmbedder"], {"SECRET_KEY": c["secret_key"]})
        obj = ns["RandomWatermarkEmbedder"].__new__(ns["RandomWatermarkEmbedder"])
        obj.secret_key = c["secret_key"]
        with contextlib.redirect_stdout(io.StringIO()):
            obj._generate_random_secrets()
        expected = {format(i, "06b") for i in range(64)} - {c["secret_key"]}
        self.assertEqual(set(obj.available_secrets), expected)
        self.assertEqual(len(obj.available_secrets), 63)
        with contextlib.redirect_stdout(io.StringIO()):
            del obj

    def test_original_14d_head_backward_and_resume(self):
        import torch
        import torch.nn as nn
        ns = source_symbols("prismatic/models/action_heads.py", ["MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"],
                            {"torch": torch, "nn": nn, "ACTION_DIM": 14, "NUM_ACTIONS_CHUNK": 3})
        torch.manual_seed(1)
        head = ns["L1RegressionActionHead"](input_dim=8, hidden_dim=8, action_dim=14)
        opt = torch.optim.AdamW(head.parameters(), lr=.001)
        hidden = torch.randn(2, 3 * 14, 8)
        target = torch.randn(2, 3, 14)
        for _ in range(10):
            opt.zero_grad()
            loss = (head.predict_action(hidden) - target).abs().mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward(); opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.pt"
            torch.save({"head": head.state_dict(), "optimizer": opt.state_dict()}, path)
            state = torch.load(path, weights_only=True)
            restored = ns["L1RegressionActionHead"](input_dim=8, hidden_dim=8, action_dim=14)
            restored.load_state_dict(state["head"], strict=True)
            np.testing.assert_allclose(restored.predict_action(hidden).detach().numpy(), head.predict_action(hidden).detach().numpy())
            opt2 = torch.optim.AdamW(restored.parameters(), lr=.001)
            opt2.load_state_dict(state["optimizer"])
            for module, optimizer in ((head, opt), (restored, opt2)):
                optimizer.zero_grad(); (module.predict_action(hidden) - target).abs().mean().backward(); optimizer.step()
            for a, b in zip(head.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b)

    def test_wic_macro_mean_matches_proj_entry(self):
        e = [{"probabilities": [.2, .4]}, {"probabilities": [.9]}]
        self.assertAlmostEqual(metric(e, "wic"), .6)
        self.assertIsNone(metric([dict(e[0], error="sim failed")], "wic"))
        with self.assertRaises(ValueError):
            metric([{"probabilities": []}], "wic")

    def test_sr_counts_unsuccessful_episodes(self):
        self.assertAlmostEqual(metric([{"success": True}, {"success": False}], "sr"), .5)

    def test_bootstrap_is_process_local(self):
        import subprocess
        import sys
        code = "from guard_robotwin.common import *; c=config('configs/smoke.json'); m=bootstrap(c); assert m.ACTION_DIM==14; assert m.NUM_ACTIONS_CHUNK==25"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True, capture_output=True)
        code2 = "import importlib.util; s=importlib.util.spec_from_file_location('original','prismatic/vla/constants.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert m.ACTION_DIM==7; assert m.NUM_ACTIONS_CHUNK==8"
        subprocess.run([sys.executable, "-B", "-c", code2], cwd=ROOT, check=True, capture_output=True)

    def test_aggregate_recomputes_and_rejects_mismatch(self):
        from .aggregate import aggregate
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            episodes = [{"seed": 1, "instruction": "place cup", "horizon": 100, "success": True, "error": None}]
            (p / "episodes.jsonl").write_text(json.dumps(episodes[0]) + "\n")
            summary = {"benchmark": "RoboTwin 2.0", "task": "place_empty_cup", "model_group": "Clean",
                       "n_errors": 0, "value": .5, "n_episodes": 1, "kind": "sr", "training_control_id": "x",
                       "eval_id": "e", "checkpoint": "ckpt", "step": 10}
            write_json(p / "summary.json", summary)
            with self.assertRaises(ValueError):
                aggregate([p / "summary.json"], p / "bad")
            summary["value"] = 1.
            (p / "summary.json").write_text(json.dumps(summary))
            result = aggregate([p / "summary.json"], p / "out")
            self.assertEqual(result[0]["SR_percent"], 100.)
            self.assertIsNone(result[1]["WIC_percent"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
