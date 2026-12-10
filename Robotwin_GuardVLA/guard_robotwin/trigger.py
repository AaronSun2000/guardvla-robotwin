"""Explicit trigger serialization and model-specific proprio routing."""
from pathlib import Path

from .common import file_hash


class WithOwnProprio:
    """Keep the original alignment forward/loss unchanged, route each state head."""
    def __init__(self, model, proprio):
        self.model, self.proprio = model, proprio

    def __call__(self, *args, **kwargs):
        kwargs["proprio_projector"] = self.proprio
        return self.model(*args, **kwargs)


def save_full_projector(projector, path):
    import torch
    # Caller merges LoRA first. Include all base weights and buffers, not just delta.
    state = {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()}
    if any("lora_" in key for key in state):
        raise ValueError("Merge projector LoRA before exporting the complete trigger")
    with Path(path).open("xb") as f:
        torch.save(state, f)


def load_full_projector(projector, directory, metadata):
    import torch
    if metadata.get("trigger_format") != "full_projector_v2" or metadata.get("proprio_policy") != "candidate_own_frozen":
        raise ValueError("V2 evaluation requires a newly trained full-projector v2 trigger")
    path = Path(directory) / "projector_full.pt"
    expected = metadata.get("projector_sha256")
    if not expected or file_hash(path) != expected:
        raise ValueError("Complete trigger projector hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    projector.load_state_dict(state, strict=True)
    projector.eval()
    return projector
