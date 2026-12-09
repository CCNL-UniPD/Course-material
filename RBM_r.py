"""
Restricted Boltzmann Machine (RBM) in PyTorch
---------------------------------------------
Implementation aligned with Zorzi lab MATLAB code (deeptrain_GPU.m / rbm_GPU.m).
Supports explicit biological sparsity penalty and initial weight scaling.
Uses standard (Hinton/MATLAB) momentum: v = m * v + lr * grad.
"""

import math
import torch
import torch.nn as nn


class RBM:
    """
    Restricted Boltzmann Machine with optional sparsity penalty on hidden units.
    """

    def __init__(
        self,
        visible_units,
        hidden_units,
        learning_rate=0.05,
        momentum=0.5,
        weight_decay=0.0002,
        weight_std=0.1,         # Matches MATLAB: vishid = 0.1 * randn
        xavier_init=False,
        sparsity_target=None,   # e.g. 0.05 for Layer 3 (Zorzi lab: spars_factor = 0.05)
        sparsity_rate=0.1,      # Penalty multiplier (Zorzi lab: epsilonhb = 0.1)
        use_gpu=False,
    ):
        self.visible_units = visible_units
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.weight_std = weight_std
        self.xavier_init = xavier_init
        self.sparsity_target = sparsity_target
        self.sparsity_rate = sparsity_rate
        self.use_gpu = use_gpu

        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )

        # Weight initialization matching MATLAB's 0.1 * randn
        if xavier_init:
            std = math.sqrt(2.0 / (visible_units + hidden_units))
            init_w = torch.randn(visible_units, hidden_units, device=self.device) * std
        else:
            init_w = torch.randn(visible_units, hidden_units, device=self.device) * weight_std

        self.W = nn.Parameter(init_w, requires_grad=False)
        self.v_bias = nn.Parameter(
            torch.zeros(visible_units, device=self.device), requires_grad=False
        )
        self.h_bias = nn.Parameter(
            torch.zeros(hidden_units, device=self.device), requires_grad=False
        )

        # Momentum buffers
        self.W_momentum = torch.zeros_like(self.W.data)
        self.v_bias_momentum = torch.zeros_like(self.v_bias.data)
        self.h_bias_momentum = torch.zeros_like(self.h_bias.data)

    @torch.no_grad()
    def sample_hidden(self, v):
        """Compute hidden probabilities p(h=1|v) and binary samples."""
        v = v.to(self.device)
        h_prob = torch.sigmoid(v @ self.W + self.h_bias)
        h_sample = torch.bernoulli(h_prob)
        return h_prob, h_sample

    @torch.no_grad()
    def sample_visible(self, h):
        """Compute visible probabilities p(v=1|h) and binary samples."""
        h = h.to(self.device)
        v_prob = torch.sigmoid(h @ self.W.T + self.v_bias)
        v_sample = torch.bernoulli(v_prob)
        return v_prob, v_sample

    @torch.no_grad()
    def to_hidden(self, v):
        return self.sample_hidden(v)

    @torch.no_grad()
    def to_visible(self, h):
        return self.sample_visible(h)

    @torch.no_grad()
    def forward(self, v):
        h_prob, _ = self.sample_hidden(v)
        return h_prob

    @torch.no_grad()
    def contrastive_divergence(self, v_data, k=1, return_hidden=False):
        """
        Perform k-step Contrastive Divergence (CD-k) with optional sparsity penalty
        and standard (Hinton/MATLAB) momentum.
        """
        v_data = v_data.to(self.device)
        batch_size = v_data.size(0)

        # 1. Positive phase
        h_prob_pos, h_sample_pos = self.sample_hidden(v_data)

        # 2. Negative phase (k steps Gibbs sampling starting from h_sample_pos)
        h_sample_neg = h_sample_pos
        for step in range(k):
            v_prob_neg, _ = self.sample_visible(h_sample_neg)
            if step < k - 1:
                h_prob_neg, h_sample_neg = self.sample_hidden(v_prob_neg)
            else:
                h_prob_neg, _ = self.sample_hidden(v_prob_neg)

        # 3. Compute gradients
        positive_grad = (v_data.T @ h_prob_pos) / batch_size
        negative_grad = (v_prob_neg.T @ h_prob_neg) / batch_size

        dW = positive_grad - negative_grad - self.weight_decay * self.W.data
        dv_bias = (v_data - v_prob_neg).mean(dim=0)
        dh_bias = (h_prob_pos - h_prob_neg).mean(dim=0)

        # 4. Standard Hinton/MATLAB momentum update: v = momentum * v + lr * grad
        self.W_momentum.mul_(self.momentum).add_(dW, alpha=self.learning_rate)
        self.v_bias_momentum.mul_(self.momentum).add_(dv_bias, alpha=self.learning_rate)
        self.h_bias_momentum.mul_(self.momentum).add_(dh_bias, alpha=self.learning_rate)

        self.W.data.add_(self.W_momentum)
        self.v_bias.data.add_(self.v_bias_momentum)
        self.h_bias.data.add_(self.h_bias_momentum)

        # 5. Sparsity penalty (directly matches MATLAB deeptrain_GPU.m lines 73-79)
        if self.sparsity_target is not None:
            Q = h_prob_pos.mean(dim=0)  # average activation per hidden unit
            if Q.mean() > self.sparsity_target:
                self.h_bias.data.sub_(self.sparsity_rate * (Q - self.sparsity_target))

        # 6. Reconstruction MSE loss
        loss = float(torch.mean((v_data - v_prob_neg) ** 2).item())

        if return_hidden:
            return loss, h_prob_pos
        return loss

    def __repr__(self):
        return (
            f"RBM({self.visible_units} -> {self.hidden_units}, "
            f"lr={self.learning_rate}, momentum={self.momentum}, "
            f"sparsity={self.sparsity_target})"
        )
