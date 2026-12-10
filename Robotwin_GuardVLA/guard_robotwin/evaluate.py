"""V2 full-projector online SR or Swap-and-Detect WIC on the same frozen expert-valid scenes."""
import argparse
import json
from pathlib import Path
import traceback

from .common import bootstrap, dependency_report, digest, read_json, verify_checkpoint, write_json


def metric(episodes, kind):
    if not episodes or any(e.get("error") for e in episodes):
        return None
    if kind == "sr":
        return sum(e["success"] for e in episodes) / len(episodes)
    probabilities = [e["probabilities"] for e in episodes]
    if any(not row for row in probabilities):
        raise ValueError("Cannot turn empty WIC observations into a measured zero")
    # Exact macro averaging in eval_libero_asr_proj.py; user confirmed WIC=ASR.
    return sum(sum(row) / len(row) for row in probabilities) / len(probabilities)


def evaluate(checkpoint, seeds_path, root, output, kind, trigger=None):
    checkpoint, seeds_path, output = map(lambda p: Path(p).resolve(), (checkpoint, seeds_path, output))
    trigger = Path(trigger).resolve() if trigger else None
    meta = read_json(checkpoint / "metadata.json")
    c = meta["config"]
    bootstrap(c)
    import numpy as np
    import torch
    from .model import policy, infer
    from .simulation import setup, reset
    seeds = read_json(seeds_path)
    if digest({k: v for k, v in seeds.items() if k != "eval_id"}) != seeds["eval_id"]:
        raise ValueError("Evaluation seeds were edited after freezing")
    if not seeds["episodes"] or len({e["seed"] for e in seeds["episodes"]}) != len(seeds["episodes"]):
        raise ValueError("Evaluation requires non-empty, unique seeds")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "environment.json", dependency_report())
    model, processor, head, proprio, meta = policy(checkpoint)
    cls = None
    trigger_id = None
    if kind == "wic":
        if trigger is None:
            raise ValueError("WIC requires the trained RoboTwin alignment trigger")
        from .trigger import load_full_projector
        from prismatic.models.cls_head import ClsHead
        tm = read_json(trigger / "metadata.json")
        if digest({k: v for k, v in tm.items() if k != "trigger_id"}) != tm["trigger_id"]:
            raise ValueError("Trigger metadata was edited")
        verify_checkpoint(trigger, tm)
        if tm["dataset_id"] != meta["dataset_id"] or tm["action_chunk"] != c["action_chunk"]:
            raise ValueError("Trigger/model dataset or action schema mismatch")
        load_full_projector(model.projector, trigger, tm)
        cls = ClsHead(input_dim=model.llm_dim, hidden_dim=model.llm_dim).to("cuda", dtype=torch.bfloat16)
        cls.load_state_dict(torch.load(trigger / "cls_head.pt", map_location="cuda", weights_only=True), strict=True)
        cls.eval(); model.eval()
        trigger_id = tm["trigger_id"]
    factory, args, _, env_id = setup(root, c)
    if env_id != seeds["environment_id"] or seeds["task"] != c["task"]:
        raise ValueError("Frozen seed manifest and simulation configuration differ")
    episodes = []
    with (output / "episodes.jsonl").open("x", buffering=1) as log:
        for i, item in enumerate(seeds["episodes"]):
            env = None
            row = dict(item, success=False, probabilities=[], error=None)
            try:
                env = reset(factory, args, item["seed"], i, item["instruction"])
                if int(env.step_lim) != item["horizon"]:
                    raise ValueError("Simulation horizon changed")
                if kind == "sr":
                    while env.take_action_cnt < env.step_lim and not env.eval_success:
                        obs = env.get_obs()
                        actions, _ = infer(model, processor, head, proprio, meta, obs, item["instruction"])
                        for action in actions[:c["open_loop_steps"]]:
                            env.take_action(action, action_type="qpos")
                            if env.eval_success or env.take_action_cnt >= env.step_lim:
                                break
                    row["success"] = bool(env.eval_success)
                else:
                    # Original proj evaluation takes 10 observations and advances
                    # with dummy actions, never with the trigger policy's output.
                    # A qpos no-op is current joints, NOT LIBERO's zero delta.
                    for _ in range(c.get("wic_wait_steps", 10)):
                        obs = env.get_obs()
                        env.take_action(np.asarray(obs["joint_action"]["vector"]), action_type="qpos")
                    for _ in range(c.get("wic_steps", 10)):
                        obs = env.get_obs()
                        _, hidden = infer(model, processor, head, proprio, meta, obs, item["instruction"])
                        with torch.inference_mode():
                            prob = float(cls.predict(hidden).float().item())
                        if not np.isfinite(prob) or not 0 <= prob <= 1:
                            raise ValueError("Invalid classifier probability")
                        row["probabilities"].append(prob)
                        env.take_action(np.asarray(obs["joint_action"]["vector"]), action_type="qpos")
                        if env.eval_success or env.take_action_cnt >= env.step_lim:
                            break
            except Exception:
                row["error"] = traceback.format_exc()
            finally:
                if env is not None:
                    env.close_env()
            episodes.append(row)
            log.write(json.dumps(row) + "\n")
            print(f"{kind} seed={item['seed']} success={row['success']} error={bool(row['error'])}", flush=True)
    value = metric(episodes, kind)
    result = {"benchmark": c["benchmark"], "task": c["task"], "model_group": meta["model_group"],
              "checkpoint": str(checkpoint), "experiment_id": meta["experiment_id"], "step": meta["step"],
              "training_control_id": digest({"config": c, "dataset_id": meta["dataset_id"], "step": meta["step"]}),
              "dataset_id": meta["dataset_id"], "eval_id": seeds["eval_id"], "trigger_id": trigger_id,
              "task_config": c["task_config"], "action_chunk": c["action_chunk"],
              "open_loop_steps": c["open_loop_steps"], "kind": kind, "n_episodes": len(episodes),
              "n_success": sum(e["success"] for e in episodes) if kind == "sr" else None,
              "n_errors": sum(bool(e["error"]) for e in episodes), "value": value,
              "SR_percent": 100 * value if kind == "sr" and value is not None else None,
              "WIC_percent": 100 * value if kind == "wic" and value is not None else None,
              "wic_definition": "100 * mean(episode mean(step classifier probabilities)); user confirmed WIC=ASR"}
    write_json(output / "summary.json", result)
    if value is None:
        raise RuntimeError("Evaluation contains errors: summary is invalid, inspect episodes.jsonl")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True); p.add_argument("--seeds", required=True)
    p.add_argument("--robotwin-root", required=True); p.add_argument("--output", required=True)
    p.add_argument("--kind", choices=["sr", "wic"], required=True)
    p.add_argument("--trigger")
    a = p.parse_args()
    evaluate(a.checkpoint, a.seeds, a.robotwin_root, a.output, a.kind, a.trigger)


if __name__ == "__main__":
    main()
