"""Implementations of various action heads, which serve as alternatives to VLM sequential token prediction."""

import math

import numpy as np
import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX

class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x


class MLPResNet(nn.Module):
    """MLP with residual connection blocks."""
    def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_resnet_blocks.append(MLPResNetBlock(dim=hidden_dim))
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)
        x = self.layer_norm1(x)  # shape: (batch_size, input_dim)
        x = self.fc1(x)  # shape: (batch_size, hidden_dim)
        x = self.relu(x)  # shape: (batch_size, hidden_dim)
        for block in self.mlp_resnet_blocks:
            x = block(x)  # shape: (batch_size, hidden_dim)
        x = self.layer_norm2(x)  # shape: (batch_size, hidden_dim)
        x = self.fc2(x)  # shape: (batch_size, output_dim)
        return x


class ClsHead(nn.Module):
    """Simple MLP-based classification head that predicts whether a model is tag_vla (label=1) or not (label=0)."""
    def __init__(
        self,
        input_dim=4096,
        hidden_dim=4096,
    ):
        super().__init__()
        # input_dim is hidden_dim
        # Model input dimension: ACTION_DIM * hidden_dim (for each chunk)
        # Model output dimension: 1 (probability for each chunk)
        self.model = MLPResNet(
            num_blocks=2, input_dim=input_dim*ACTION_DIM, hidden_dim=hidden_dim, output_dim=1
        )

    def predict(self, actions_hidden_states):
        # actions_hidden_states: hidden states from the model
        # - shape: (batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, hidden_dim)
        # Returns probability for binary classification: probability of being tag_vla (label=1) for each sample
        # - shape: (batch_size, 1)
        batch_size = actions_hidden_states.shape[0]
        # Reshape to (batch_size, NUM_ACTIONS_CHUNK, ACTION_DIM * hidden_dim)
        rearranged_actions_hidden_states = actions_hidden_states.reshape(batch_size, NUM_ACTIONS_CHUNK, -1)
        # Predict probability for each chunk: (batch_size, NUM_ACTIONS_CHUNK, 1)
        logits = self.model(rearranged_actions_hidden_states)  # (batch_size, NUM_ACTIONS_CHUNK, 1)
        probs = torch.sigmoid(logits)  # (batch_size, NUM_ACTIONS_CHUNK, 1)
        # Average over NUM_ACTIONS_CHUNK dimension
        probs_mean = probs.mean(dim=1)  # (batch_size, 1)
        return probs_mean

