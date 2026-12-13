"""Formal experiment entry points. Only GPU placement and input paths vary."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from guard_robotwin.common import config, digest, file_hash, group_mode, read_json, write_json

GROUPS = ("Clean", "Watermarked", "Other")
SFT = dict(max_steps=35000, save_freq=5000, decay_step=25000, learning_rate=5e-4,
           batch_size=1, lora_rank=32, lora_dropout=0., train_seed=42, split_seed=42,
           val_fraction=.05, image_aug=True, use_proprio=True, use_film=False,
           gradient_checkpointing=True, data_workers=4, secret_key="010101",
           task_config="demo_clean", image_decoder="legacy_bgr", image_size=256,
           action_chunk=25, open_loop_steps=25, wic_wait_steps=10, wic_steps=10)
GLOBAL_BATCH = 32
ALIGN = dict(steps=2000, batch_size=1, accumulation=4,
             triplet_margin=.5, supervised_loss_weight=2.)
SCENES, FIRST_SEED = 50, 100000
WM = ROOT / "prismatic/vla/watermark_ckpt"
WM_SHA = "aa874922d223f9334ba7fb2283f75ba1e2d585450eae9d22ac82e44c3ce77098"
STEP = f"step-{SFT['max_steps']:07d}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_fields(actual, expected, label):
    wrong = [f"{k}={actual.get(k)!r} (expected {v!r})"
             for k, v in expected.items() if actual.get(k) != v]
    require(not wrong, f"{label} conflicts with formal settings. " + ", ".join(wrong))


def fresh(path):
    require(not path.exists() and not path.is_symlink(),
            f"Output already exists: {path}. Use a new RUN_ROOT to preserve previous results.")


def devices(stage, dry):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        if dry:
            count = int(os.environ.get("N_GPU", 8))
        else:
            import torch
            count = torch.cuda.device_count()
            if "N_GPU" in os.environ:
                count = min(count, int(os.environ["N_GPU"]))
        ids = list(map(str, range(count)))
    else:
        ids = mask.split(",")
    require(ids and len(set(ids)) == len(ids) and all(
        re.fullmatch(r"(?:0|[1-9][0-9]*|GPU-[0-9a-fA-F-]+)", item) for item in ids),
        "Invalid or empty CUDA_VISIBLE_DEVICES")
    if stage in GROUPS:
        n = len(ids) if mask is not None else int(os.environ.get("N_GPU", len(ids)))
        require(n in (1, 2, 4, 8) and n <= len(ids),
                "SFT needs 1/2/4/8 visible GPUs. Check N_GPU and CUDA_VISIBLE_DEVICES.")
    elif stage == "align":
        n = 3 if len(ids) >= 3 else 1
    else:
        n = min(len(ids), 6)
    if not dry:
        import torch
        require(n <= torch.cuda.device_count(), f"{n} CUDA devices requested, fewer available")
    return ids[:n]


def run_command(args, ids, dry):
    cmd = [str(x) for x in args]
    mask = ",".join(ids)
    print(f"CUDA_VISIBLE_DEVICES={mask} {shlex.join(cmd)}", flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=mask))


def formal_config(n, vla, watermark):
    c = config(ROOT / "configs/formal.json")
    c.update(SFT, world_size=n, grad_accumulation_steps=GLOBAL_BATCH // n,
             vla_path=vla, watermark_model_path=str(watermark))
    require(group_mode(c, "Other") == "random", "Other must use random keys")
    return c


def verify_config(c):
    n = c["world_size"]
    require(n in (1, 2, 4, 8), "Invalid SFT world size")
    check_fields(c, dict(SFT, grad_accumulation_steps=GLOBAL_BATCH // n),
                 "Stored SFT config. For a smoke run choose a NEW RUN_ROOT")
    require(c.get("watermark_image_size", 224) == 224, "Expected the original 224px watermark")
    group_mode(c, "Other")


def train(group, root, ids, dry, prepare_only):
    path = root / "config-formal.json"
    old = config(path) if path.exists() else None
    if old:
        verify_config(old)
    vla = os.environ.get("VLA_PATH") or (old and old["vla_path"])
    require(vla or dry, "Set VLA_PATH to the OpenVLA-7B base model")
    # Prefer the packaged 224px model even in a shell used for a public 400px run.
    wm = (WM if (WM / "saved_model.pb").is_file()
          else Path(os.environ.get("WATERMARK_PATH") or WM))
    if old:
        wm = Path(old["watermark_model_path"])
    c = formal_config(len(ids), vla or "<VLA_PATH>", wm)
    if old:
        check_fields(old, c, "Existing config-formal.json. Keep all three groups identical")
        c = old
    print(f"{group} / {group_mode(c, group)}: {c['max_steps']} updates, "
          f"batch {len(ids)} x 1 x {c['grad_accumulation_steps']} = {GLOBAL_BATCH}, "
          f"lr {c['learning_rate']} x0.1 at {c['decay_step']}, save every {c['save_freq']}, "
          "LoRA r32/alpha16/dropout0, seed 42", flush=True)
    if not dry:
        require(wm.is_absolute() and (wm / "saved_model.pb").is_file(),
                f"Missing original SavedModel at {wm}. Set WATERMARK_PATH to its directory.")
        require(file_hash(wm / "saved_model.pb") == WM_SHA, "Unexpected watermark SHA-256")
        require(Path(vla).is_absolute() and (Path(vla) / "config.json").is_file(),
                "Set VLA_PATH to the absolute OpenVLA-7B directory containing config.json")
        out = root / f"formal-{group}"
        if not prepare_only:
            fresh(out)
        if not old:
            write_json(path, c)
    manifest = root / "prepared/manifest.json"
    if not manifest.is_file():
        cache = root / "cache"
        if not (cache / "source_hashes.json").is_file():
            if not dry:
                raw = Path(os.environ.get("DATA_ROOT", ""))
                require(raw.is_absolute() and (raw / "instructions").is_dir()
                        and len(list((raw / "data").glob("episode*.hdf5"))) >= 2,
                        "Set DATA_ROOT to an absolute directory containing data/ and instructions/")
                fresh(cache)
            run_command(["bash", "scripts/run.sh", "cache"], ids, dry)
        os.environ["CACHE_ROOT"] = str(cache)
        run_command(["bash", "scripts/run.sh", "prepare"], ids, dry)
    if not dry:
        report = read_json(root / "data-check/data_check.json")
        require(report["dataset_id"] == read_json(manifest)["dataset_id"],
                "Data check and prepared dataset do not match")
    if prepare_only:
        return
    run_command([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                 "--nnodes=1", f"--nproc_per_node={len(ids)}", HERE / "worker.py",
                 "--config", path, "--manifest", manifest, "--group", group,
                 "--output", root / f"formal-{group}"], ids, dry)


def checkpoints(root, dry):
    paths = {g: root / f"formal-{g}" / STEP for g in GROUPS}
    if not dry or (root / "config-formal.json").is_file():
        c = config(root / "config-formal.json")
        verify_config(c)
    if not dry:
        dataset = read_json(root / "prepared/manifest.json")["dataset_id"]
        for group, path in paths.items():
            m = read_json(path / "metadata.json")
            check_fields(m, dict(step=SFT["max_steps"], model_group=group, dataset_id=dataset,
                                 effective_batch_size=GLOBAL_BATCH), str(path))
            # The training loader can resolve a Hub revision from a floating model ID.
            if group == GROUPS[0] and not c.get("vla_revision"):
                c["vla_revision"] = m["config"].get("vla_revision")
            require(m["config"] == c, f"Inconsistent checkpoint configuration at {path}")
            require((path / "heads.pt").is_file() and (path / "adapter").is_dir()
                    and (path / "processor").is_dir(), f"Incomplete checkpoint at {path}")
    return paths


def align(root, ids, dry):
    paths = checkpoints(root, dry)
    if not dry:
        fresh(root / "trigger")
    print("Align: AdamW 5e-4 x0.1 after 1000 steps, triplet margin 0.5, BCE weight 2")
    run_command([sys.executable, "-B", "-m", "guard_robotwin.align_flexible",
                 "--placement", "multi" if len(ids) == 3 else "single",
                 "--clean", paths["Clean"], "--watermarked", paths["Watermarked"],
                 "--other", paths["Other"], "--manifest", root / "prepared/manifest.json",
                 "--steps", ALIGN["steps"], "--batch-size", ALIGN["batch_size"],
                 "--accumulation", ALIGN["accumulation"], "--output", root / "trigger"], ids, dry)


def verify_scenes(path):
    m = read_json(path)
    seeds = [e["seed"] for e in m["episodes"]]
    require(len(seeds) == SCENES and len(set(seeds)) == SCENES
            and seeds == sorted(seeds) and FIRST_SEED <= seeds[0] and seeds[-1] < FIRST_SEED + 1000
            and m["instruction_type"] == "seen" and m["task_config"] == "demo_clean"
            and m["eval_id"] == digest({k: v for k, v in m.items() if k != "eval_id"}),
            f"Incompatible frozen scenes at {path}. Expected 50 formal scenes, seen instructions.")


def evaluate(root, ids, dry):
    paths = checkpoints(root, dry)
    trigger = root / "trigger"
    seeds = root / "eval-scenes/seeds.json"
    jobs = [(g, kind) for g in GROUPS for kind in ("sr", "wic")]
    sim = os.environ.get("ROBOTWIN_ROOT", "<ROBOTWIN_ROOT>")
    if not dry:
        tm = read_json(trigger / "metadata.json")
        check_fields(tm, dict(ALIGN, trigger_format="full_projector_v2", action_chunk=SFT["action_chunk"],
                               proprio_policy="candidate_own_frozen",
                               checkpoints={g: str(p.resolve()) for g, p in paths.items()},
                               dataset_id=read_json(root / "prepared/manifest.json")["dataset_id"]),
                     "Align checkpoint")
        require(tm["trigger_id"] == digest({k: v for k, v in tm.items() if k != "trigger_id"}),
                "Align metadata failed the integrity check")
        for name in ("projector_full.pt", "cls_head.pt"):
            require((trigger / name).is_file(), f"Missing {trigger / name}")
        require(Path(sim).is_absolute() and Path(sim).is_dir(), "Set ROBOTWIN_ROOT")
        fresh(root / "paper-table")
        for g, kind in jobs:
            fresh(root / f"{g}-{kind}")
    if not seeds.is_file():
        run_command([sys.executable, "-B", "-m", "guard_robotwin.simulation",
                     "--config", root / "config-formal.json", "--robotwin-root", sim,
                     "--count", SCENES, "--start-seed", FIRST_SEED, "--instruction-type", "seen",
                     "--output", seeds.parent], ids[:1], dry)
    if not dry:
        verify_scenes(seeds)

    def per_device(i):
        for group, kind in jobs[i::len(ids)]:
            cmd = [sys.executable, "-B", "-m", "guard_robotwin.evaluate", "--kind", kind,
                   "--checkpoint", paths[group], "--seeds", seeds, "--robotwin-root", sim,
                   "--output", root / f"{group}-{kind}"]
            if kind == "wic":
                cmd += ["--trigger", trigger]
            run_command(cmd, [ids[i]], dry)

    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        list(pool.map(per_device, range(len(ids))))
    run_command(["bash", "scripts/stage3_evaluate.sh", "--table-only"], ids[:1], dry)
    if not dry:
        print((root / "paper-table/results.md").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*GROUPS, "align", "test"))
    p.add_argument("--dry-run", action="store_true", help="Print launch commands without writing or allocating GPUs")
    p.add_argument("--prepare-only", action="store_true", help="Prepare SFT data and exit before GPU training")
    args = p.parse_args()
    if args.prepare_only and args.stage not in GROUPS:
        p.error("--prepare-only is only available for SFT")
    root = Path(os.environ.get("RUN_ROOT", "/RUN_ROOT" if args.dry_run else ""))
    require(root.is_absolute(), "Set RUN_ROOT to an absolute formal experiment path")
    root = root.resolve()
    os.environ.update(RUN_ROOT=str(root), PYTHON=sys.executable, PYTHONHASHSEED="0",
                      PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0",
                      PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for k in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ.setdefault(k, "1")
    for k in ("TRAIN_STEPS", "ALIGN_STEPS", "ALIGN_BATCH", "ALIGN_ACCUMULATION",
              "EVAL_SCENES", "WATERMARK_IMAGE_SIZE", "DATA_WORKERS"):
        if k in os.environ:
            print(f"Formal profile ignores {k}={os.environ.pop(k)}", flush=True)
    # Preparing the data on a CPU node is safe given an explicit target topology.
    plan_only = args.prepare_only and ("N_GPU" in os.environ or "CUDA_VISIBLE_DEVICES" in os.environ)
    ids = devices(args.stage, args.dry_run or plan_only)
    if args.stage in GROUPS:
        train(args.stage, root, ids, args.dry_run, args.prepare_only)
    elif args.stage == "align":
        align(root, ids, args.dry_run)
    else:
        evaluate(root, ids, args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Formal run stopped: {error}")
