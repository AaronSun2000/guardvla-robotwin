"""Derive paper tables from actual summary + episode logs; never insert reference SR."""
import argparse
import csv
import json
import math
from pathlib import Path

from .common import digest, read_json, write_json
from .evaluate import metric


def aggregate(inputs, output):
    rows = {}
    controls, evaluations, triggers = set(), set(), set()
    for path in inputs:
        path = Path(path)
        s = read_json(path)
        if s["benchmark"] != "RoboTwin 2.0" or s["task"] != "place_empty_cup":
            raise ValueError("Mixed benchmark/task results")
        if s["n_errors"] or s["value"] is None:
            raise ValueError(f"Invalid evaluation: {path}")
        episodes = [json.loads(line) for line in (path.parent / "episodes.jsonl").read_text().splitlines()]
        value = metric(episodes, s["kind"])
        if len(episodes) != s["n_episodes"] or not math.isclose(value, s["value"], abs_tol=1e-10):
            raise ValueError(f"Summary disagrees with raw episodes: {path}")
        if len({e["seed"] for e in episodes}) != len(episodes):
            raise ValueError("Duplicate episode seeds")
        controls.add(s["training_control_id"])
        evaluations.add((s["eval_id"], tuple((e["seed"], e["instruction"], e["horizon"]) for e in episodes)))
        group = s["model_group"]
        if group not in ("Clean", "Watermarked", "Other"):
            raise ValueError(group)
        row = rows.setdefault(group, {"benchmark": s["benchmark"], "task": s["task"], "group": group,
                                     "SR_percent": None, "WIC_percent": None,
                                     "checkpoint": s["checkpoint"], "step": s["step"], "n_episodes": len(episodes)})
        if row["checkpoint"] != s["checkpoint"] or row["step"] != s["step"]:
            raise ValueError("SR and WIC must refer to the same checkpoint")
        name = "SR_percent" if s["kind"] == "sr" else "WIC_percent"
        if row[name] is not None:
            raise ValueError(f"Duplicate result for {group}/{s['kind']}")
        row[name] = 100 * value
        if s["kind"] == "wic":
            triggers.add(s["trigger_id"])
            means = [sum(e["probabilities"]) / len(e["probabilities"]) for e in episodes]
            row["WIC_episode_std_percent"] = 100 * (sum((v-value)**2 for v in means) / len(means)) ** .5
    if len(controls) > 1 or len(evaluations) > 1 or len(triggers) > 1:
        raise ValueError("Non-comparable training budgets, seeds, triggers")
    table = [rows.get(g, {"benchmark": "RoboTwin 2.0", "task": "place_empty_cup", "group": g,
                         "SR_percent": None, "WIC_percent": None})
             for g in ("Clean", "Watermarked", "Other")]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "results.json", table)
    fields = ["benchmark", "task", "group", "SR_percent", "WIC_percent"]
    with (output / "results.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows({k: r.get(k) for k in fields} for r in table)
    def cells(r):
        return [r["benchmark"], r["task"], r["group"],
                "待测" if r["SR_percent"] is None else f"{r['SR_percent']:.2f}",
                "待测" if r["WIC_percent"] is None else f"{r['WIC_percent']:.2f}"]
    md = "| Benchmark | Task | Group | SR (%) | WIC (%) |\n|---|---|---|---:|---:|\n"
    md += "\n".join("| " + " | ".join(cells(r)) + " |" for r in table) + "\n"
    (output / "results.md").write_text(md)
    tex = "\\begin{tabular}{lllrr}\nBenchmark & Task & Group & SR (\\%) & WIC (\\%) \\\\\n\\hline\n"
    tex += "\n".join(" & ".join(x.replace("_", r"\_").replace("待测", "--").replace("待判定", "--") for x in cells(r)) + r" \\" for r in table)
    (output / "results.tex").write_text(tex + "\n\\end{tabular}\n")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="*", default=[]); p.add_argument("--output", required=True)
    a = p.parse_args()
    aggregate(a.inputs, a.output)


if __name__ == "__main__":
    main()
