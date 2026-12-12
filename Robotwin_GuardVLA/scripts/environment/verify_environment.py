"""Real environment smoke checks; no checkpoint/asset downloads or synthetic SR/WIC.

Each section runs in a separate process, so TensorFlow cannot reserve the GPUs
used by torch/NCCL. Exit nonzero for any failure; skipped checks remain pending.
"""
import argparse
from datetime import datetime, timezone, timedelta
import importlib
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PACKAGE))
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["PYTHONNOUSERSITE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def core():
    require(sys.version_info[:2] == (3, 10), "Python 3.10 required")
    pins = {}
    for line in (HERE / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            actual = metadata.version(name)
            require(actual == expected, f"{name}: expected {expected}, found {actual}")
            pins[name] = actual
    for name, expected in {"torch": "2.4.1", "torchvision": "0.19.1", "torchaudio": "2.4.1",
                           "flash-attn": "2.6.3", "transformers": "4.40.1", "dlimp": "0.0.1"}.items():
        actual = metadata.version(name)
        require(actual.split("+")[0] == expected, f"Unexpected {name}: {actual}")
        pins[name] = actual
    sources = json.loads((HERE / "sources.json").read_text())
    for name in ("transformers", "dlimp", "pytorch3d", "nvidia-curobo"):
        record = metadata.distribution(name).read_text("direct_url.json")
        require(record is not None, f"Missing source provenance: {name}")
        actual = json.loads(record)
        require(actual.get("vcs_info", {}).get("commit_id") == sources[name]["commit"], f"Wrong source commit for {name}")
        require(actual.get("url", "").rstrip("/") == sources[name]["url"].rstrip("/"), f"Wrong source repository for {name}")

    import numpy as np
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    require(float(tf.reduce_sum(tf.constant([1.0, 2.0])).numpy()) == 3.0, "TF CPU computation failed")
    import bchlib
    bch = bchlib.BCH(137, 5)
    packet = bytearray("010101 ", "utf-8")
    encoded = packet + bch.encode(packet)
    require(len(encoded) * 8 + 4 == 100, "Original 100-bit watermark BCH encoding changed")
    import dlimp  # noqa: F401
    import tensorflow_datasets  # noqa: F401
    import tensorflow_graphics  # noqa: F401
    import tensorflow_probability  # noqa: F401
    import tensorflow_addons  # noqa: F401
    import torchvision  # noqa: F401
    import torchaudio  # noqa: F401
    import peft  # noqa: F401
    import diffusers  # noqa: F401
    from guard_robotwin.common import bootstrap, config
    bootstrap(config(PACKAGE / "configs/smoke.json"))
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction  # noqa: F401
    from prismatic.extern.hf.processing_prismatic import PrismaticProcessor  # noqa: F401
    from prismatic.models.projectors import ProprioProjector  # noqa: F401
    from prismatic.vla.watermark import WatermarkEmbedder  # noqa: F401
    for name in ("sapien.core", "mplib", "toppra", "open3d", "pytorch3d.ops", "curobo.wrap.reacher.motion_gen"):
        importlib.import_module(name)
    from transformers.models.llama.modeling_llama import LlamaFlashAttention2
    source = inspect.getsource(LlamaFlashAttention2)
    # Provenance above is the decisive check. The full causal/bidirectional
    # behavior still needs the real OpenVLA checkpoint smoke described in docs.
    require("flash_attn" in source or "_flash_attention_forward" in source, "Missing Llama FlashAttention path")
    print(json.dumps({"python": sys.version, "versions": pins, "tf_devices": [d.name for d in tf.config.get_visible_devices()],
                      "bch_packet_bits": 100, "numpy": np.__version__}, indent=2))


GPU_TARGETS = {"A100": ((8, 0), 70), "H200": ((9, 0), 130)}


def cuda_devices(torch, expected, gpu_model):
    require(torch.version.cuda == "12.1", f"Expected cu121 torch, got {torch.version.cuda}")
    require(torch.cuda.is_available(), "CUDA unavailable: check NVIDIA driver/container GPU access")
    require(torch.cuda.device_count() == expected, f"Expected {expected} visible GPUs, found {torch.cuda.device_count()}; check CUDA_VISIBLE_DEVICES")
    architecture, min_memory_gib = GPU_TARGETS[gpu_model]
    devices = []
    for index in range(expected):
        prop = torch.cuda.get_device_properties(index)
        require(gpu_model in prop.name and (prop.major, prop.minor) == architecture,
                f"Expected {gpu_model} sm_{architecture[0]}{architecture[1]}: {prop.name}")
        memory_gib = prop.total_memory / 1024**3
        require(memory_gib >= min_memory_gib,
                f"Expected a full {gpu_model} (at least {min_memory_gib} GiB); found {memory_gib:.1f} GiB")
        with torch.cuda.device(index):
            a = torch.randn(64, 64, device=f"cuda:{index}", dtype=torch.bfloat16, requires_grad=True)
            (a @ a.T).float().square().mean().backward()
            require(torch.isfinite(a.grad).all().item(), f"Non-finite CUDA gradient on GPU {index}")
            torch.cuda.synchronize(index)
        devices.append({"index": index, "name": prop.name, "memory_gib": prop.total_memory / 1024**3})
    return devices


def cuda(expected, gpu_model="A100"):
    import torch

    devices = cuda_devices(torch, expected, gpu_model)
    from flash_attn import flash_attn_func
    q = torch.randn(1, 16, 4, 32, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    out = flash_attn_func(q, q, q, causal=False)
    out.float().square().mean().backward()
    require(torch.isfinite(out).all().item() and torch.isfinite(q.grad).all().item(), "FlashAttention forward/backward failed")
    from pytorch3d.ops import knn_points
    cloud = torch.randn(1, 16, 3, device="cuda:0", requires_grad=True)
    distances = knn_points(cloud, cloud.detach() + 0.1, K=1).dists
    distances.sum().backward()
    require(torch.isfinite(cloud.grad).all().item(), "PyTorch3D CUDA extension failed")
    import warp as wp
    wp.init()
    require(wp.is_cuda_available(), "Curobo Warp backend has no CUDA")
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    pose = Pose(position=torch.zeros((1, 3), device="cuda:0"),
                quaternion=torch.tensor([[1., 0., 0., 0.]], device="cuda:0"))
    matrix = pose.get_matrix()
    require(torch.isfinite(matrix).all().item(), "Curobo pose operation failed")
    require(TensorDeviceType().device.type == "cuda", "Curobo is not using CUDA")
    print(json.dumps({"gpus": devices, "torch": torch.__version__, "cuda": torch.version.cuda,
                      "flash_attention_backward": "passed", "pytorch3d_cuda_backward": "passed"}, indent=2))


def nccl():
    import torch
    import torch.distributed as dist
    index = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(index)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    try:
        value = torch.tensor(float(dist.get_rank() + 1), device=f"cuda:{index}")
        dist.all_reduce(value)
        expected = dist.get_world_size() * (dist.get_world_size() + 1) / 2
        require(value.item() == expected, "NCCL all_reduce returned wrong value")
        if dist.get_rank() == 0:
            print(f"NCCL all_reduce passed across {dist.get_world_size()} GPUs")
    finally:
        dist.destroy_process_group()


def sapien_render():
    import numpy as np
    import sapien.core as sapien
    # Use the same ray-tracing setup as the pinned RoboTwin Base_Task.
    engine = sapien.Engine()
    renderer = sapien.SapienRenderer()
    engine.set_renderer(renderer)
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")
    scene = engine.create_scene()
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 0, -1], [1, 1, 1])
    camera = scene.add_camera("environment-smoke", 32, 32, 1.0, 0.1, 10)
    camera.set_pose(sapien.Pose([0, 0, 1]))
    scene.step()
    scene.update_render()
    camera.take_picture()
    color = camera.get_picture("Color")
    require(color.shape[:2] == (32, 32) and np.isfinite(color).all(), "Invalid SAPIEN image")
    print("SAPIEN Vulkan ray-tracing camera rendered successfully (no task assets loaded)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=("core", "cuda", "nccl", "sapien"))
    p.add_argument("--expected-gpus", type=int, default=8)
    p.add_argument("--gpu-model", choices=GPU_TARGETS, default="A100")
    p.add_argument("--skip-runtime-checks", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    require(args.expected_gpus > 0, "--expected-gpus must be positive")
    if args.worker:
        {"core": core, "cuda": lambda: cuda(args.expected_gpus, args.gpu_model), "nccl": nccl, "sapien": sapien_render}[args.worker]()
        return
    p.error("--output is required") if args.output is None else None
    require(not args.output.exists(), "Refuse to overwrite an existing verification report")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
              "expected_gpus": args.expected_gpus, "gpu_model": args.gpu_model, "checks": {},
              "real_checkpoint_forward_backward": "pending", "robotwin_task_with_assets": "pending"}
    for section in ("core", "cuda", "nccl", "sapien"):
        if args.skip_runtime_checks and section != "core":
            report["checks"][section] = {"status": "pending", "reason": "explicit --skip-runtime-checks"}
            continue
        command = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", section,
                   "--expected-gpus", str(args.expected_gpus), "--gpu-model", args.gpu_model]
        if section == "nccl":
            command = [sys.executable, "-I", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                       f"--nproc-per-node={args.expected_gpus}", *command[2:]]
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        # TF disables its own GPUs before any computation. Keep the torch GPU
        # mask available to planner modules that may initialize CUDA on import.
        print(f"Checking {section} ...", flush=True)
        try:
            proc = subprocess.Popen(command, env=env, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                log, _ = proc.communicate(timeout=360)
            except subprocess.TimeoutExpired:
                # Kill the whole torchrun worker group, not just its parent.
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()
                raise
            report["checks"][section] = {"status": "passed" if proc.returncode == 0 else "failed",
                                          "returncode": proc.returncode, "log": log}
            print(log, end="", flush=True)
        except Exception:
            report["checks"][section] = {"status": "failed", "log": traceback.format_exc()}
        # A missing import/driver should not launch 8 predictably failing workers.
        if report["checks"][section]["status"] == "failed":
            for remaining in ("core", "cuda", "nccl", "sapien"):
                report["checks"].setdefault(remaining, {"status": "pending", "reason": f"blocked by {section}"})
            break
    failed = any(item["status"] == "failed" for item in report["checks"].values())
    report["status"] = "failed" if failed else ("runtime_pending" if args.skip_runtime_checks else "environment_smoke_passed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"{report['status']}: {args.output}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
