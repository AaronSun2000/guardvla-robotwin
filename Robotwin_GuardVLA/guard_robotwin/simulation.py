"""Verified legacy RoboTwin API, with fixed source version and frozen seeds."""
import argparse
import importlib
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback

from .common import PIN, bootstrap, config, digest, file_hash, seed_everything, write_json


def setup(root, c):
    import yaml
    root = Path(root).resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        raise ValueError(f"Unsupported RoboTwin commit {actual}; expected {PIN}")
    changed = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "envs", "task_config", "script",
                                       ":(exclude)task_config/_embodiment_config.yml"], text=True)
    if changed:
        raise ValueError("Pinned RoboTwin environment/config sources contain local changes")
    for p in (root, root / "description/utils"):
        sys.path.insert(0, str(p))
    os.chdir(root)  # RoboTwin uses relative asset/config paths; extension outputs are absolute.
    def yaml_read(path):
        with Path(path).open() as f:
            return yaml.safe_load(f)
    args = yaml_read(root / "task_config" / (c["task_config"] + ".yml"))
    if args["embodiment"] != [c["embodiment"]]:
        raise ValueError("Simulation embodiment differs from training contract")
    embodiments = yaml_read(root / "task_config/_embodiment_config.yml")
    robot_file = embodiments[c["embodiment"]]["file_path"]
    robot_config = yaml_read(Path(robot_file) / "config.yml")
    if len(robot_config["arm_joints_name"][0]) != 6 or len(robot_config["arm_joints_name"][1]) != 6:
        raise ValueError("Expected two 6-joint arms")
    camera = yaml_read(root / "task_config/_camera_config.yml")[args["camera"]["head_camera_type"]]
    args.update(task_name=c["task"], task_config=c["task_config"], left_robot_file=robot_file,
                right_robot_file=robot_file, dual_arm_embodied=True,
                left_embodiment_config=robot_config, right_embodiment_config=robot_config,
                head_camera_h=camera["h"], head_camera_w=camera["w"],
                eval_mode=True, save_data=False, collect_data=False, eval_video_log=False, render_freq=0)
    env_class = getattr(importlib.import_module("envs." + c["task"]), c["task"])
    def factory():
        return env_class()
    from generate_episode_instructions import generate_episode_descriptions
    fingerprint = digest({"args": args, "commit": actual,
                          "robot_config_sha256": file_hash(Path(robot_file) / "config.yml")})
    return factory, args, generate_episode_descriptions, fingerprint


def reset(factory, args, seed, episode, instruction=None):
    seed_everything(seed)
    env = factory()
    try:
        env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **args)
        if instruction is not None:
            env.set_instruction(instruction=instruction)
        return env
    except Exception:
        env.close_env()
        raise


def freeze_seeds(c, root, output, count, start_seed, max_attempts, instruction_type):
    if count <= 0 or max_attempts < count:
        raise ValueError("count must be positive and max_attempts >= count")
    bootstrap(c)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    factory, args, descriptions, fingerprint = setup(root, c)
    accepted, rejected = [], []
    for seed in range(start_seed, start_seed + max_attempts):
        env = None
        try:
            env = reset(factory, args, seed, len(accepted))
            info = env.play_once()
            if not (env.plan_success and env.check_success()):
                raise ValueError("Expert planning or success check failed")
            # Same official generator; freeze the chosen text before any model runs.
            choices = descriptions(c["task"], [info["info"]], 1)[0][instruction_type]
            instruction = random.Random(seed).choice(choices)
            accepted.append({"seed": seed, "instruction": instruction, "horizon": int(env.step_lim)})
            print(f"Accepted seed {seed} ({len(accepted)}/{count})", flush=True)
        except Exception:
            rejected.append({"seed": seed, "error": traceback.format_exc()})
        finally:
            if env is not None:
                env.close_env()
        if len(accepted) == count:
            break
    write_json(output / "expert_rejections.json", rejected)
    if len(accepted) != count:
        raise RuntimeError(f"Only {len(accepted)} expert-valid seeds; see {output}/expert_rejections.json")
    manifest = {"task": c["task"], "task_config": c["task_config"], "robotwin_commit": PIN,
                "environment_id": fingerprint, "instruction_type": instruction_type, "episodes": accepted,
                "selection": "first expert-valid seeds in ascending order, no model inference"}
    manifest["eval_id"] = digest(manifest)
    write_json(output / "seeds.json", manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True); p.add_argument("--robotwin-root", required=True)
    p.add_argument("--output", required=True); p.add_argument("--count", type=int, default=50)
    p.add_argument("--start-seed", type=int, default=100000); p.add_argument("--max-attempts", type=int, default=1000)
    p.add_argument("--instruction-type", choices=["seen", "unseen"], default="seen")
    a = p.parse_args()
    freeze_seeds(config(a.config), a.robotwin_root, a.output, a.count, a.start_seed, a.max_attempts, a.instruction_type)


if __name__ == "__main__":
    main()
