"""Load repository model classes directly; never rewrite a base checkpoint."""
from pathlib import Path

from .common import bootstrap, config, configure_tensorflow, read_json, verify_checkpoint


def load_base(c, device="cuda"):
    bootstrap(c)
    configure_tensorflow()
    import torch
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticProcessor, PrismaticImageProcessor
    from transformers import AutoConfig, AutoImageProcessor, AutoProcessor
    AutoConfig.register("openvla", OpenVLAConfig, exist_ok=True)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor, exist_ok=True)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor, exist_ok=True)
    cfg = OpenVLAConfig.from_pretrained(c["vla_path"], revision=c.get("vla_revision"))
    c["vla_revision"] = c.get("vla_revision") or getattr(cfg, "_commit_hash", None)
    processor = PrismaticProcessor.from_pretrained(c["vla_path"], revision=c.get("vla_revision"))
    model = OpenVLAForActionPrediction.from_pretrained(c["vla_path"], config=cfg,
                                                     torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="flash_attention_2",
                                                     revision=c.get("vla_revision"))
    model.vision_backbone.set_num_images_in_input(3)
    model.config.use_cache = False
    return model.to(device), processor


def new_heads(model, c, device="cuda"):
    import torch
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    # Always initialize fresh 14D heads. No LIBERO action/proprio weights are loaded.
    head = L1RegressionActionHead(input_dim=model.llm_dim, hidden_dim=model.llm_dim, action_dim=14)
    proprio = ProprioProjector(llm_dim=model.llm_dim, proprio_dim=14)
    return head.to(device, dtype=torch.bfloat16), proprio.to(device, dtype=torch.bfloat16)


def policy(checkpoint, device="cuda"):
    import torch
    checkpoint = Path(checkpoint)
    meta = read_json(checkpoint / "metadata.json")
    verify_checkpoint(checkpoint, meta)
    c = meta["config"]
    bootstrap(c)
    from peft import PeftModel
    model, processor = load_base(c, device)
    from prismatic.extern.hf.processing_prismatic import PrismaticProcessor, PrismaticImageProcessor
    processor = PrismaticProcessor.from_pretrained(checkpoint / "processor")
    model = PeftModel.from_pretrained(model, checkpoint / "adapter").merge_and_unload()
    head, proprio = new_heads(model, c, device)
    state = torch.load(checkpoint / "heads.pt", map_location=device, weights_only=True)
    head.load_state_dict(state["action_head"], strict=True)
    proprio.load_state_dict(state["proprio_projector"], strict=True)
    model.norm_stats = {"robotwin_place_empty_cup": meta["statistics"]}
    model.config.norm_stats = model.norm_stats
    model.eval(); head.eval(); proprio.eval()
    return model, processor, head, proprio, meta


def infer(model, processor, head, proprio, meta, obs, instruction):
    import numpy as np
    import torch
    from PIL import Image
    from .data import normalize, rgb_frame
    c = meta["config"]
    images = [rgb_frame(np.asarray(obs["observation"][camera]["rgb"]), None, c["image_size"])
              for camera in c["cameras"]]
    prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
    inputs = processor(prompt, Image.fromarray(images[0]), return_tensors="pt")
    # Match the exact image transform used by the training RLDSBatchTransform.
    pixels = [processor.image_processor.apply_transform(Image.fromarray(x)) for x in images]
    device = next(model.parameters()).device
    inputs["pixel_values"] = torch.cat(pixels, dim=0).unsqueeze(0).to(device, dtype=torch.bfloat16)
    ids = inputs["input_ids"].to(device)
    attn = inputs["attention_mask"].to(device)
    # Original predict_action appends this token without extending attention_mask.
    # Supply it here with its matching mask to keep input lengths consistent.
    if ids[0, -1].item() != 29871:
        ids = torch.cat([ids, torch.full((1, 1), 29871, device=device, dtype=ids.dtype)], dim=1)
        attn = torch.cat([attn, torch.ones((1, 1), device=device, dtype=attn.dtype)], dim=1)
    state = normalize(np.asarray(obs["joint_action"]["vector"], dtype=np.float32), meta["statistics"]["proprio"])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid online 14D proprioception")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        actions, hidden = model.predict_action(input_ids=ids, attention_mask=attn,
                                              pixel_values=inputs["pixel_values"],
                                              unnorm_key="robotwin_place_empty_cup", proprio=state[None],
                                              proprio_projector=proprio, action_head=head, use_film=False)
    if actions.shape != (c["action_chunk"], 14) or not np.isfinite(actions).all():
        raise ValueError("Non-finite actions or invalid action shape")
    # Preserve the existing head output; no LIBERO gripper sign/binary conversion.
    return actions, hidden
