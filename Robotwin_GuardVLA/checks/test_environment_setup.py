"""CPU-only safety/control-flow tests. No conda/pip/network/GPU installation.

Run: python3 -B checks/test_environment_setup.py
Mocked install success does not establish runtime compatibility.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
INSTALL = PACKAGE / "scripts/setup_environment.sh"
MANAGE = PACKAGE / "scripts/environment/manage.py"
spec = importlib.util.spec_from_file_location("fresh_environment_manage", MANAGE)
manage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manage)


class EnvironmentSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guardvla-env-test-")
        self.root = Path(self.temp.name).resolve()
        self.prefix = self.root / "fresh env"
        self.work = self.root / "fresh setup"

    def tearDown(self):
        self.temp.cleanup()

    def run_installer(self, *options, env=None):
        return subprocess.run(["bash", str(INSTALL), "--prefix", str(self.prefix),
                               "--work-dir", str(self.work), *options], env=env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)

    def helper(self, command, resume=0):
        return subprocess.run([sys.executable, "-I", str(MANAGE), command,
                               "--prefix", str(self.prefix), "--work-dir", str(self.work),
                               "--package-root", str(PACKAGE), "--resume", str(resume)],
                              text=True, capture_output=True)

    def test_dry_run_creates_nothing(self):
        proc = self.run_installer("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertFalse(self.work.exists())
        self.assertFalse(self.prefix.exists())
        self.assertIn("DRY RUN", proc.stdout)

    def test_gpu_models_select_separate_architectures(self):
        for name, arch in (("A100", "8.0"), ("H200", "9.0")):
            with self.subTest(gpu_model=name):
                proc = self.run_installer("--gpu-model", name, "--dry-run")
                self.assertEqual(proc.returncode, 0, proc.stdout)
                self.assertIn(f"GPU target: {name} (CUDA arch {arch})", proc.stdout)

    def test_resume_rejects_different_gpu_model(self):
        proc = self.helper("init")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_installer("--gpu-model", "H200", "--resume", "--dry-run")
        self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_existing_environment_rejected_before_mutation(self):
        self.prefix.mkdir()
        sentinel = self.prefix / "original-vla.txt"
        sentinel.write_text("keep me")
        proc = self.run_installer("--dry-run")
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(sentinel.read_text(), "keep me")
        self.assertFalse(self.work.exists())

    def test_unowned_resume_rejected(self):
        self.work.mkdir()
        proc = self.run_installer("--resume", "--dry-run")
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertFalse(self.prefix.exists())

    def test_owned_resume_and_changed_target(self):
        proc = self.helper("init")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.run_installer("--resume", "--dry-run").returncode, 0)
        self.prefix = self.root / "another env"
        self.assertNotEqual(self.run_installer("--resume", "--dry-run").returncode, 0)

    def test_code_and_nested_paths_rejected(self):
        self.prefix = PACKAGE / "would-be-env"
        self.assertNotEqual(self.run_installer("--dry-run").returncode, 0)
        self.assertFalse(self.prefix.exists())
        self.prefix = self.work / "nested-env"
        self.assertNotEqual(self.run_installer("--dry-run").returncode, 0)
        self.assertFalse(self.work.exists())

    def test_symlink_rejected(self):
        real = self.root / "old-env"
        real.mkdir()
        self.prefix.symlink_to(real, target_is_directory=True)
        self.assertNotEqual(self.run_installer("--dry-run").returncode, 0)
        self.assertEqual(list(real.iterdir()), [])

    def test_shell_metacharacters_remain_literal(self):
        self.prefix = self.root / "env$(touch DO_NOT_CREATE) `literal` '"
        proc = self.run_installer("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn(str(self.prefix), proc.stdout)
        self.assertFalse((PACKAGE / "DO_NOT_CREATE").exists())
        self.assertFalse(self.prefix.exists())

    def test_bad_arguments_rejected(self):
        for args in [("--expected-gpus", "0"), ("--prefix",), ("--unknown",)]:
            self.assertNotEqual(self.run_installer(*args).returncode, 0)
        self.assertFalse(self.work.exists())

    def test_patch_transforms_match_official_intent(self):
        s = 'with open(filename, "r") as f:\n    content = f.read()\n'
        changed, n = manage.transforms("sapien", s)
        self.assertEqual(n, 1)
        self.assertIn('encoding="utf-8"', changed)
        self.assertEqual(manage.transforms("sapien", changed)[1], 0)
        m = "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:\n    break\n"
        changed, n = manage.transforms("mplib", m)
        self.assertEqual(n, 1)
        self.assertNotIn("or collide", changed)
        self.assertIn("or not within_joint_limit:", changed)

    def fake_server(self):
        fake = self.root / "fakebin"
        fake.mkdir()
        events = self.root / "events.jsonl"
        script = "#!" + sys.executable + "\n" + r'''
import json, os, pathlib, subprocess, sys
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ['TEST_EVENTS'], 'a') as f:
    f.write(json.dumps([name] + args) + '\n')
if name == 'uname':
    print('Linux' if args == ['-s'] else 'x86_64')
elif name == 'nvidia-smi':
    print('NVIDIA A100-SXM4-80GB, 550.54.15, 81920 MiB')
elif name == 'conda':
    if args[0] == 'create':
        prefix = pathlib.Path(args[args.index('--prefix') + 1])
        (prefix / 'bin').mkdir(parents=True)
        (prefix / 'conda-meta').mkdir()
        (prefix / 'conda-meta/history').write_text('mock environment')
        for target in ('python', 'nvcc', 'x86_64-conda-linux-gnu-cc', 'x86_64-conda-linux-gnu-c++'):
            (prefix / 'bin' / target).symlink_to(pathlib.Path(os.environ['TEST_FAKEBIN']) / target)
    elif args[0] == 'list': print('@EXPLICIT')
elif name == 'python':
    if '-m' in args and args[args.index('-m') + 1] == 'pip':
        if os.environ.get('TEST_FAIL_PIP') == '1': sys.exit(37)
    elif any(a.endswith('/verify_environment.py') for a in args):
        if os.environ.get('TEST_FAIL_VERIFY') == '1': sys.exit(42)
        print('MOCK control-flow verifier; not a real environment check')
    elif any(a.endswith('/manage.py') for a in args):
        index = next(i for i,a in enumerate(args) if a.endswith('/manage.py'))
        if args[index + 1] == 'urls':
            sys.exit(subprocess.call([os.environ['TEST_REAL_PYTHON']] + args))
    else: sys.exit(88)
elif name == 'nvcc': print('Cuda compilation tools, release 12.1')
'''
        for name in ("uname", "nvidia-smi", "conda", "python", "nvcc", "x86_64-conda-linux-gnu-cc", "x86_64-conda-linux-gnu-c++"):
            path = fake / name
            path.write_text(script)
            path.chmod(0o755)
        env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"],
                   CONDA_EXE=str(fake / "conda"), TEST_EVENTS=str(events), TEST_FAKEBIN=str(fake),
                   TEST_REAL_PYTHON=sys.executable)
        return env, events

    def test_full_install_and_resume_are_targeted(self):
        env, events = self.fake_server()
        proc = self.run_installer(env=env)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        before = events.read_text().splitlines()
        calls = [json.loads(x) for x in before]
        create = next(x for x in calls if x[:2] == ["conda", "create"])
        self.assertNotIn("--clone", create)
        self.assertEqual(create[create.index("--prefix") + 1], str(self.prefix))
        proc = self.run_installer("--resume", env=env)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        resumed = [json.loads(x) for x in events.read_text().splitlines()[len(before):]]
        self.assertFalse(any(x[:2] == ["conda", "create"] for x in resumed))
        self.assertTrue(any(any(a.endswith("/verify_environment.py") for a in x) for x in resumed))
        self.assertFalse((self.work / ".install-lock").exists())

    def test_pip_failure_propagates_and_releases_lock(self):
        env, events = self.fake_server()
        env["TEST_FAIL_PIP"] = "1"
        proc = self.run_installer(env=env)
        self.assertEqual(proc.returncode, 37, proc.stdout)
        self.assertTrue((self.work / "stages/conda.done").exists())
        self.assertFalse((self.work / "stages/torch.done").exists())
        self.assertFalse((self.work / ".install-lock").exists())
        self.assertNotIn("ENVIRONMENT SMOKE PASSED", proc.stdout)

    def test_runtime_failure_never_reports_success(self):
        env, events = self.fake_server()
        env["TEST_FAIL_VERIFY"] = "1"
        proc = self.run_installer(env=env)
        self.assertEqual(proc.returncode, 42, proc.stdout)
        self.assertFalse((self.work / ".install-lock").exists())
        self.assertNotIn("ENVIRONMENT SMOKE PASSED", proc.stdout)

    def test_explicit_skip_reports_pending(self):
        env, events = self.fake_server()
        proc = self.run_installer("--skip-runtime-checks", env=env)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("VERIFICATION PENDING", proc.stdout)
        self.assertNotIn("ENVIRONMENT SMOKE PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
