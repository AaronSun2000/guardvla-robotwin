"""Process-local configuration, source reuse, provenance, and output guards."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = "44a3ff4a88b04315fd273cac5295ba76d0b48a68"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    """Never overwrite a completed artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config(path):
    c = read_json(path)
    required = dict(task="place_empty_cup", action_dim=14, proprio_dim=14,
                    action_representation="absolute_qpos_next_frame", normalization="bounds",
                    embodiment="aloha-agilex", robotwin_commit=PIN,
                    cameras=["head_camera", "left_camera", "right_camera"])
    for key, value in required.items():
        if c.get(key) != value:
            raise ValueError(f"Unsupported {key}: {c.get(key)!r}; expected {value!r}")
    if not 1 <= c["open_loop_steps"] <= c["action_chunk"]:
        raise ValueError("open_loop_steps must be in [1, action_chunk]")
    for k in ("action_chunk", "batch_size", "grad_accumulation_steps", "max_steps", "save_freq"):
        if not isinstance(c[k], int) or isinstance(c[k], bool) or c[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    if c.get("use_film"):
        raise ValueError("This minimal additive implementation supports use_film=false only")
    if not c.get("use_proprio"):
        raise ValueError("This profile requires 14D proprioception")
    if not 0 < c["val_fraction"] < 1:
        raise ValueError("val_fraction must be in (0,1)")
    return c


def bootstrap(c):
    """Install constants BEFORE any Prismatic package import. No source writes."""
    sys.dont_write_bytecode = True
    # Transformers' optional TensorFlow backend is unnecessary for the PyTorch
    # VLA. Explicit StegStamp TensorFlow imports still work.
    os.environ["USE_TF"] = "0"
    name = "prismatic.vla.constants"
    if any(k == "prismatic" or k.startswith("prismatic.") for k in sys.modules):
        old = sys.modules.get(name)
        if old and (old.ACTION_DIM, old.NUM_ACTIONS_CHUNK, old.SECRET_KEY) == (14, c["action_chunk"], c["secret_key"]):
            return old
        raise RuntimeError("Start a fresh process: Prismatic was imported before RoboTwin bootstrap")
    spec = importlib.util.spec_from_file_location(name, ROOT / "prismatic/vla/constants.py")
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    mod.ROBOT_PLATFORM = "ROBOTWIN"
    mod.ACTION_DIM = mod.PROPRIO_DIM = 14
    mod.NUM_ACTIONS_CHUNK = c["action_chunk"]
    mod.ACTION_PROPRIO_NORMALIZATION_TYPE = mod.NormalizationType.BOUNDS
    mod.SECRET_KEY = c["secret_key"]
    mod.SECRET_LENGTH = len(c["secret_key"])
    sys.modules[name] = mod
    return mod


def configure_tensorflow():
    """Set TF to CPU before importing data modules or initializing StegStamp."""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as e:
        raise RuntimeError("TensorFlow GPU initialized before RoboTwin setup; use a fresh process") from e


def verify_checkpoint(path, metadata):
    for relative, expected in metadata.get("weights_sha256", {}).items():
        if file_hash(Path(path) / relative) != expected:
            raise ValueError(f"Checkpoint file changed: {relative}")


def source_symbols(relative_path, names, namespace):
    """Execute selected original definitions, avoiding script-level side effects.

    In particular, do not execute original WANDB credentials, decorators, model
    file synchronization, or training main functions. Algorithms remain original.
    """
    path = ROOT / relative_path
    parsed = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise RuntimeError(f"Original API changed in {relative_path}: expected {names}")
    for n in nodes:
        n.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def group_mode(c, group):
    if group == "Clean":
        return "none"
    if group == "Watermarked":
        return "fixed"
    d = c.get("other_definition")
    if not isinstance(d, dict) or not d.get("libero_evidence"):
        raise ValueError("Other requires other_definition with mode and libero_evidence; see AUDIT.md")
    if d.get("mode") != "random":
        raise ValueError("Other must reuse the original random watermark protocol")
    return d["mode"]


def dependency_report():
    import importlib.metadata
    import platform
    import subprocess
    result = {"python": sys.version, "platform": platform.platform(), "packages": {}, "package_sources": {}}
    for name in ("torch", "torchvision", "transformers", "peft", "tensorflow", "tensorflow-datasets",
                 "h5py", "numpy", "sapien", "bchlib", "diffusers", "timm", "opencv-python", "flash-attn"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    for name in ("transformers", "dlimp", "torch", "curobo"):
        try:
            source = importlib.metadata.distribution(name).read_text("direct_url.json")
            result["package_sources"][name] = json.loads(source) if source else None
        except importlib.metadata.PackageNotFoundError:
            result["package_sources"][name] = None
    try:
        result["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as e:
        result["nvidia_smi"] = str(e)
    return result
