"""Start a real pinned simulator and execute one legal absolute qpos hold action."""
import argparse
from pathlib import Path

from .common import bootstrap, config, dependency_report, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True); p.add_argument("--robotwin-root", required=True)
    p.add_argument("--seed", type=int, default=100000); p.add_argument("--output", required=True)
    a = p.parse_args()
    c = config(a.config)
    bootstrap(c)
    import numpy as np
    from .simulation import setup, reset
    output = Path(a.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dependency_report()
    factory, args, _, env_id = setup(a.robotwin_root, c)
    env = reset(factory, args, a.seed, 0)
    try:
        obs = env.get_obs()
        q = np.asarray(obs["joint_action"]["vector"])
        if q.shape != (14,) or not np.isfinite(q).all():
            raise ValueError("Invalid simulation qpos")
        images = {}
        for camera in c["cameras"]:
            rgb = np.asarray(obs["observation"][camera]["rgb"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"Invalid {camera} RGB")
            images[camera] = list(rgb.shape)
        before = env.take_action_cnt
        env.take_action(q, action_type="qpos")
        if env.take_action_cnt != before + 1:
            raise ValueError("Simulator did not execute the action")
        report.update(check="real simulator and one legal qpos action", passed=True,
                      environment_id=env_id, seed=a.seed, cameras=images, proprio_shape=list(q.shape))
    finally:
        env.close_env()
    write_json(output / "simulation_check.json", report)
    print("Real simulator smoke test passed")


if __name__ == "__main__":
    main()
