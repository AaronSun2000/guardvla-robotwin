"""Additive stage-2 entry: one or three GPUs, with the original alignment math.

This file preserves align.py unchanged. Only placement/preflight and CLI differ;
checks/test_stage2_placement.py verifies that the remaining training AST matches.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .common import bootstrap, digest, file_hash, read_json, seed_everything, source_symbols, write_json


def placement_devices(mode, visible_gpus):
    """Logical devices after CUDA_VISIBLE_DEVICES; the shared trigger stays on 0."""
    if mode not in ("single", "multi"):
        raise ValueError("placement must be single or multi")
    required = 1 if mode == "single" else 3
    if visible_gpus < required:
        raise RuntimeError(f"{mode} placement requires {required} visible GPU(s); found {visible_gpus}")
    return {"Watermarked": "cuda:0", "Clean": "cuda:0" if mode == "single" else "cuda:1",
            "Other": "cuda:0" if mode == "single" else "cuda:2"}


def align(clean, watermarked, other, manifest, output, steps, batch_size, accumulation, *, placement="single"):
    paths = {"Clean": Path(clean).resolve(), "Watermarked": Path(watermarked).resolve(), "Other": Path(other).resolve()}
    metadata = {g: read_json(p / "metadata.json") for g, p in paths.items()}
    c = metadata["Watermarked"]["config"]
    bootstrap(c)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from prismatic.models.cls_head import ClsHead
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from .data import RawDataset, make_transform
    from .model import policy
    from .trigger import save_full_projector
    from .placement import SharedProjector, ModelRoute
    if min(steps, batch_size, accumulation) <= 0:
        raise ValueError("steps, batch-size, accumulation must be positive")
    for g, m in metadata.items():
        if m["model_group"] != g or m["dataset_id"] != metadata["Watermarked"]["dataset_id"]:
            raise ValueError("Alignment requires Clean/Watermarked/Other from the identical split")
        if m["step"] != metadata["Watermarked"]["step"] or m["config"] != c:
            raise ValueError("Alignment controls must have the same training budget and configuration")
    # Validate placement before creating outputs or loading any 7B model.
    devices = placement_devices(placement, torch.cuda.device_count())
    torch.cuda.set_device(0)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(c["train_seed"])
    models = {}
    proprios = {}
    processor = proprio = None
    for g, p in paths.items():
        model, proc, unused_head, prop, _ = policy(p, devices[g])
        del unused_head
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        models[g] = model
        prop.eval()
        for parameter in prop.parameters():
            parameter.requires_grad_(False)
        proprios[g] = prop
        if g == "Watermarked":
            processor = proc
    forwards = {g: ModelRoute(m, proprios[g], devices[g], "cuda:0") for g, m in models.items()}
    target = models["Watermarked"]
    # The same target-module discovery and loss functions as original align_proj.
    ns = source_symbols("vla-scripts/align_proj.py", ["find_target_modules"], {"torch": torch})
    common = get_peft_model(target.projector, LoraConfig(r=c["lora_rank"], lora_alpha=min(c["lora_rank"], 16),
                            lora_dropout=c["lora_dropout"], target_modules=ns["find_target_modules"](target.projector),
                            init_lora_weights="gaussian"))
    for m in models.values():
        m.projector = SharedProjector(common, "cuda:0")
    classifier = ClsHead(input_dim=target.llm_dim, hidden_dim=target.llm_dim).to("cuda", dtype=torch.bfloat16)
    common.train(); classifier.train()
    losses = source_symbols("vla-scripts/loss.py", ["triplet_loss", "cls_head_cross_entropy_loss"],
                            {"torch": torch, "F": F, "nn": nn})
    namespace = {"torch": torch, "NUM_ACTIONS_CHUNK": c["action_chunk"], "ACTION_DIM": 14,
                 "get_current_action_mask": get_current_action_mask, "get_next_actions_mask": get_next_actions_mask,
                 "triplet_loss": losses["triplet_loss"], "cls_head_cross_entropy_loss": losses["cls_head_cross_entropy_loss"]}
    forward = source_symbols("vla-scripts/align_proj.py", ["run_forward_pass"], namespace)["run_forward_pass"]
    cfg = SimpleNamespace(use_proprio=True, use_diffusion=False, use_film=False, use_l1_regression=True,
                          triplet_margin=.5, supervised_loss_weight=2.)
    transform = make_transform(c, processor, "Clean")
    data = RawDataset(manifest, c, transform)
    if data.manifest["dataset_id"] != metadata["Watermarked"]["dataset_id"]:
        raise ValueError("Alignment manifest differs from SFT data")
    collator = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id)
    params = [p for module in (common, classifier) for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=c["learning_rate"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=.1)
    with (output / "train.jsonl").open("x", buffering=1) as log:
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            generator = torch.Generator().manual_seed(c["train_seed"] + step)
            rows = torch.randint(len(data), (accumulation, batch_size), generator=generator)
            for micro, row in enumerate(rows):
                batch = collator([data[(int(i), c["train_seed"] + step*batch_size*accumulation + micro*batch_size + j)] for j, i in enumerate(row)])
                batch["proprio"] = batch["proprio"].reshape(len(row), 14)
                batch = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                loss, metrics = forward(ref_vla=forwards["Clean"], target_vla=forwards["Watermarked"], noise_vla=forwards["Other"],
                                        cls_head=classifier, batch=batch, device_id="cuda", cfg=cfg,
                                        num_patches=target.vision_backbone.get_num_patches() * 3 + 1,
                                        proprio_projector=None)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite original alignment loss")
                (loss / accumulation).backward()
            if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
                raise FloatingPointError("Non-finite alignment gradients")
            optimizer.step(); scheduler.step()
            log.write(json.dumps(dict(metrics, step=step + 1)) + "\n")
            print(json.dumps(dict(metrics, step=step + 1)), flush=True)
    common.save_pretrained(output / "lora_adapter")
    save_full_projector(common.merge_and_unload(), output / "projector_full.pt")
    torch.save(classifier.state_dict(), output / "cls_head.pt")
    tm = {"trigger_format": "full_projector_v2", "proprio_policy": "candidate_own_frozen", "placement": devices,
          "projector_sha256": file_hash(output / "projector_full.pt"),
          "dataset_id": data.manifest["dataset_id"], "action_chunk": c["action_chunk"],
          "checkpoints": {g: str(p) for g, p in paths.items()}, "steps": steps,
          "batch_size": batch_size, "accumulation": accumulation,
          "triplet_margin": .5, "supervised_loss_weight": 2.,
          "classifier_sha256": file_hash(output / "cls_head.pt"),
          "algorithm": "original align_proj.py run_forward_pass + original loss.py functions"}
    tm["weights_sha256"] = {str(p.relative_to(output)): file_hash(p) for p in output.rglob("*")
                             if p.is_file() and ("lora_adapter" in p.parts or p.name in ("cls_head.pt", "projector_full.pt"))}
    tm["trigger_id"] = digest(tm)
    write_json(output / "metadata.json", tm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean", required=True); p.add_argument("--watermarked", required=True)
    p.add_argument("--other", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True); p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1); p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--placement", choices=("single", "multi"), default="single",
                   help="single: all three models on cuda:0; multi: Watermarked=0, Clean=1, Other=2")
    a = p.parse_args()
    align(a.clean, a.watermarked, a.other, a.manifest, a.output, a.steps, a.batch_size, a.accumulation,
          placement=a.placement)


if __name__ == "__main__":
    main()
