"""CPU checks for the five launchers. Never creates a real run or loads a VLA."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import launch as app


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "run with spaces"
        self.env = dict(os.environ, PYTHON=sys.executable, RUN_ROOT=str(self.root),
                        VLA_PATH="/models/openvla-7b", TRAIN_STEPS="1", ALIGN_STEPS="10",
                        DATA_WORKERS="0", EVAL_SCENES="1", WATERMARK_IMAGE_SIZE="400")
        for key in ("N_GPU", "CUDA_VISIBLE_DEVICES"):
            self.env.pop(key, None)

    def shell(self, script, mask, ok=True):
        result = subprocess.run(["bash", str(app.HERE / (script + ".sh")), "--dry-run"],
                                cwd=self.root.parent, text=True, capture_output=True,
                                env=dict(self.env, CUDA_VISIBLE_DEVICES=mask))
        self.assertEqual(result.returncode == 0, ok, result.stderr + result.stdout)
        return result.stdout if ok else result.stderr

    def test_training(self):
        for name, group, mode in (("clean", "Clean", "none"), ("watermark", "Watermarked", "fixed"),
                                  ("other", "Other", "random")):
            for n in (1, 2, 4, 8):
                output = self.shell("train_" + name, ",".join(map(str, range(n))))
                self.assertIn(f"{group} / {mode}: 35000 updates", output)
                self.assertIn(f"batch {n} x 1 x {32 // n} = 32", output)
                self.assertIn(f"--nproc_per_node={n}", output)
                self.assertIn(f"--group {group}", output)
                self.assertNotIn("config-smoke", output)
                c = app.formal_config(n, "base", app.WM)
                app.verify_config(c)
                self.assertEqual((c["learning_rate"], c["decay_step"], c["save_freq"], c["data_workers"]),
                                 (5e-4, 25000, 5000, 4))
        self.assertFalse(self.root.exists())

    def test_old_config(self):
        path = self.root / "config-formal.json"
        app.write_json(path, app.config(app.ROOT / "configs/smoke.json"))
        before = path.read_bytes()
        self.assertIn("max_steps=100", self.shell("train_clean", "0", False))
        self.assertEqual(path.read_bytes(), before)

    def test_gpu_layouts(self):
        for mask in ("0,0", "0,1,2", ""):
            self.shell("train_clean", mask, False)
        for mask, placement in (("4", "single"), ("5,2,1", "multi")):
            output = self.shell("align", mask)
            self.assertIn("CUDA_VISIBLE_DEVICES=" + mask, output)
            self.assertIn("--placement " + placement, output)
            self.assertIn("--steps 2000 --batch-size 1 --accumulation 4", output)
            self.assertEqual(output.count("step-0035000"), 3)
        for mask in ("4", "4,6", "7,6,5,4,3,2,1,0"):
            output = self.shell("test", mask)
            self.assertIn("--count 50 --start-seed 100000", output)
            self.assertEqual(output.count("--kind sr"), 3)
            self.assertEqual(output.count("--kind wic"), 3)
            self.assertEqual(output.count("--trigger"), 3)
            self.assertIn("--table-only", output)

    def test_scene_guard(self):
        for n in (1, 50):
            m = dict(instruction_type="seen", task_config="demo_clean",
                     episodes=[{"seed": 100000 + i} for i in range(n)])
            m["eval_id"] = app.digest(m)
            path = self.root / f"seeds{n}.json"
            app.write_json(path, m)
            if n == 1:
                with self.assertRaises(ValueError):
                    app.verify_scenes(path)
            else:
                app.verify_scenes(path)

    def test_reject_smoke_trigger(self):
        meta = dict(app.ALIGN, steps=10)
        app.write_json(self.root / "trigger/metadata.json", meta)
        app.write_json(self.root / "prepared/manifest.json", dict(dataset_id="trial"))
        with patch.object(app, "checkpoints", return_value={}), patch.object(app, "run_command") as run:
            with self.assertRaisesRegex(ValueError, "steps=10"):
                app.evaluate(self.root, ["0"], False)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
