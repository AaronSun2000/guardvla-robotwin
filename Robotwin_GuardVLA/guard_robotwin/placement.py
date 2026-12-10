"""Three frozen models on three GPUs, one trainable projector/classifier on GPU 0."""
import torch
from torch import nn


class SharedProjector(nn.Module):
    def __init__(self, common, device):
        super().__init__()
        self.common, self.device = common, device

    def forward(self, features):
        # Both copies remain in the autograd graph; gradients reach the same Pt.
        return self.common(features.to(self.device)).to(features.device)


class Result(dict):
    @property
    def hidden_states(self):
        return self['hidden_states']


class ModelRoute:
    def __init__(self, model, proprio, device, loss_device):
        self.model, self.proprio = model, proprio
        self.device, self.loss_device = device, loss_device

    def __call__(self, **kwargs):
        kwargs={k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()}
        kwargs['proprio_projector']=self.proprio
        out=self.model(**kwargs)
        return Result(hidden_states=(out.hidden_states[-1].to(self.loss_device),),
                      projector_features=out['projector_features'].to(self.loss_device))
