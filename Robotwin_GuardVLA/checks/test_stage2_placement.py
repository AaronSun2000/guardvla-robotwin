"""Placement contracts; CUDA comparison runs only with >=3 visible GPUs.

Run from the package: python -B checks/test_stage2_placement.py
Tiny-model gradient checks are not a full OpenVLA VRAM/runtime benchmark.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from torch import nn
import torch.nn.functional as F

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from guard_robotwin.align_flexible import placement_devices
from guard_robotwin.common import source_symbols
from guard_robotwin.placement import ModelRoute, Result, SharedProjector


class PlacementContracts(unittest.TestCase):
    def test_single_and_three_gpu_maps(self):
        self.assertEqual(set(placement_devices("single", 1).values()), {"cuda:0"})
        self.assertEqual(placement_devices("multi", 3),
                         {"Watermarked": "cuda:0", "Clean": "cuda:1", "Other": "cuda:2"})
        self.assertEqual(placement_devices("single", 8), placement_devices("single", 1))

    def test_insufficient_devices_and_invalid_mode_fail(self):
        for mode, visible in (("single", 0), ("multi", 0), ("multi", 1), ("multi", 2)):
            with self.assertRaises(RuntimeError):
                placement_devices(mode, visible)
        with self.assertRaises(ValueError):
            placement_devices("automatic", 8)

    def test_training_and_export_ast_unchanged(self):
        def function(name):
            tree = ast.parse((PACKAGE / "guard_robotwin" / name).read_text())
            return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "align")
        old, new = function("align.py"), function("align_flexible.py")
        def assignment_index(body, name):
            return next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        def dump(nodes):
            return [ast.dump(n, include_attributes=False) for n in nodes]
        # Before placement, checkpoint validation/configuration is identical.
        self.assertEqual(dump(old.body[:assignment_index(old.body, "output")]),
                         dump(new.body[:assignment_index(new.body, "devices")]))
        # From model loading through saved weights/metadata, every AST node is identical.
        self.assertEqual(dump(old.body[assignment_index(old.body, "models"):]),
                         dump(new.body[assignment_index(new.body, "models"):]))
        self.assertEqual([n.arg for n in old.args.args], [n.arg for n in new.args.args])
        self.assertEqual([n.arg for n in new.args.kwonlyargs], ["placement"])

    def gradient_trial(self, devices, routed):
        torch.manual_seed(19)
        loss_device = devices["Watermarked"]
        common = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 4)).to(loss_device)

        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 1)

            def predict(self, hidden):
                return torch.sigmoid(self.linear(hidden.mean(dim=1)))

        class FrozenModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision = nn.Linear(4, 4).requires_grad_(False)
                self.body = nn.Linear(4, 4).requires_grad_(False)

            def forward(self, pixel_values, proprio, proprio_projector, **kwargs):
                features = self.projector(self.vision(pixel_values))
                hidden = self.body(features) + proprio_projector(proprio)
                return Result(hidden_states=(hidden.unsqueeze(1),), projector_features=features)

        classifier = Classifier().to(loss_device)
        models, proprios, forwards = {}, {}, {}
        for group in ("Clean", "Watermarked", "Other"):
            device = devices[group]
            model = FrozenModel().to(device)
            prop = nn.Linear(4, 4).requires_grad_(False).to(device)
            model.projector = SharedProjector(common, loss_device) if routed else common
            model.eval()
            models[group], proprios[group] = model, prop
            if routed:
                forwards[group] = ModelRoute(model, prop, device, loss_device)
        funcs = source_symbols("vla-scripts/loss.py", ["triplet_loss", "cls_head_cross_entropy_loss"],
                               {"torch": torch, "F": F, "nn": nn})
        common.train(); classifier.train()
        loss_sum = 0.
        for micro in range(2):
            batch = {"pixel_values": torch.arange(8, dtype=torch.float32).reshape(2, 4).to(loss_device) / (4 + micro),
                     "proprio": torch.ones(2, 4, device=loss_device) * (micro + 1)}
            outputs = {}
            for group in models:
                outputs[group] = (forwards[group](**batch, proprio_projector=None) if routed else
                                  models[group](**batch, proprio_projector=proprios[group]))
            triplet = funcs["triplet_loss"](*(outputs[g]["projector_features"] for g in ("Clean", "Watermarked", "Other")), margin=.5)
            bce = []
            for group in models:
                label = torch.full((2,), float(group == "Watermarked"), device=loss_device)
                bce.append(funcs["cls_head_cross_entropy_loss"](outputs[group].hidden_states[-1], classifier, label)[0])
            loss = triplet + 2 * sum(bce) / 3
            (loss / 2).backward()
            loss_sum += loss.item() / 2
        self.assertTrue(all(m.projector.common is common for m in models.values()) if routed else
                        all(m.projector is common for m in models.values()))
        # Exclude each model's projector, which intentionally is trainable/shared.
        for model, prop in zip(models.values(), proprios.values()):
            self.assertTrue(all(p.grad is None for module in (model.vision, model.body, prop) for p in module.parameters()))
        grads = {}
        for prefix, module in (("projector", common), ("classifier", classifier)):
            for name, p in module.named_parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())
                grads[prefix + "." + name] = p.grad.detach().cpu().clone()
        self.assertGreater(sum(g.abs().sum().item() for g in grads.values()), 0)
        return loss_sum, grads

    def test_single_device_route_matches_direct_shared_model(self):
        devices = dict.fromkeys(("Clean", "Watermarked", "Other"), "cpu")
        direct_loss, direct_grads = self.gradient_trial(devices, routed=False)
        routed_loss, routed_grads = self.gradient_trial(devices, routed=True)
        self.assertAlmostEqual(direct_loss, routed_loss, places=7)
        for name in direct_grads:
            torch.testing.assert_close(direct_grads[name], routed_grads[name], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.device_count() >= 3, "Requires three real CUDA GPUs")
    def test_single_vs_three_gpu_loss_and_gradients(self):
        one_loss, one_grads = self.gradient_trial(placement_devices("single", 3), routed=True)
        multi_loss, multi_grads = self.gradient_trial(placement_devices("multi", 3), routed=True)
        self.assertAlmostEqual(one_loss, multi_loss, places=5)
        for name in one_grads:
            torch.testing.assert_close(one_grads[name], multi_grads[name], rtol=1e-4, atol=1e-5)


class ShellContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guardvla-stage2-")
        self.root = Path(self.temp.name)
        (self.root / "prepared").mkdir()
        (self.root / "prepared/manifest.json").write_text("{}")
        (self.root / "config-formal.json").write_text('{"max_steps":100}')
        for group in ("Clean", "Watermarked", "Other"):
            checkpoint = self.root / f"formal-{group}/step-0000100"
            (checkpoint / "adapter").mkdir(parents=True)
            (checkpoint / "processor").mkdir()
            (checkpoint / "metadata.json").write_text("{}")
            (checkpoint / "heads.pt").touch()
        self.calls = self.root / "calls.jsonl"
        fake = self.root / "python-spy"
        fake.write_text("#!" + sys.executable + "\n" + '''import json,os,subprocess,sys
args=sys.argv[1:]
if '-c' in args:
    sys.exit(subprocess.call([sys.executable]+args))
with open(os.environ['SPY_CALLS'],'a') as f:
    f.write(json.dumps({'args':args,'gpus':os.environ.get('CUDA_VISIBLE_DEVICES')})+'\\n')
sys.exit(int(os.environ.get('SPY_FAILURE','0')))
''')
        fake.chmod(0o755)
        self.env = dict(os.environ, RUN_ROOT=str(self.root), PYTHON=str(fake), SPY_CALLS=str(self.calls))
        for key in ("ALIGN_GPUS", "ALIGN_OUTPUT", "ALIGN_STEPS", "ALIGN_BATCH", "ALIGN_ACCUMULATION"):
            self.env.pop(key, None)

    def tearDown(self):
        self.temp.cleanup()

    def launch(self, *args):
        return subprocess.run(["bash", str(PACKAGE / "scripts/stage2_train_trigger_flexible.sh"), *args],
                              env=self.env, text=True, capture_output=True, timeout=20)

    def test_default_single_and_explicit_multi(self):
        for args, mode, mask in (((), "single", "0"), (("multi",), "multi", "0,1,2")):
            proc = self.launch(*args)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            call = json.loads(self.calls.read_text().splitlines()[-1])
            self.assertEqual(call["gpus"], mask)
            self.assertEqual(call["args"][call["args"].index("--placement") + 1], mode)
            self.assertIn("guard_robotwin.align_flexible", call["args"])

    def test_custom_physical_gpu_and_new_output(self):
        output = self.root / "single smoke trigger"
        self.env.update(ALIGN_GPUS="4", ALIGN_OUTPUT=str(output), ALIGN_STEPS="10")
        proc = self.launch("single")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        call = json.loads(self.calls.read_text())
        self.assertEqual(call["gpus"], "4")
        self.assertEqual(call["args"][call["args"].index("--output") + 1], str(output))
        self.assertEqual(call["args"][call["args"].index("--steps") + 1], "10")

    def test_invalid_masks_and_arguments_fail_before_launch(self):
        for mode, mask in (("single", "0,1"), ("multi", "0,0,1"), ("multi", "0,1"),
                           ("single", "-1"), ("multi", "0,,2"), ("single", "0,")):
            self.env["ALIGN_GPUS"] = mask
            self.assertNotEqual(self.launch(mode).returncode, 0, (mode, mask))
        self.assertNotEqual(self.launch("unknown").returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_existing_output_not_overwritten(self):
        output = self.root / "trigger"
        output.mkdir()
        sentinel = output / "metadata.json"
        sentinel.write_text("existing result")
        self.assertNotEqual(self.launch("single").returncode, 0)
        self.assertEqual(sentinel.read_text(), "existing result")
        self.assertFalse(self.calls.exists())

    def test_training_failure_propagates(self):
        self.env["SPY_FAILURE"] = "37"
        proc = self.launch("single")
        self.assertEqual(proc.returncode, 37)
        self.assertNotIn("Stage 2 finished", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
