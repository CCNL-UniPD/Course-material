"""
Deep Belief Network (DBN) with Iterative Training
--------------------------------------------------
Iterative DBN implementation (Zambra, Testolin, & Zorzi, 2022) with support
for layer-specific sparsity targets matching MATLAB deeptrain_GPU.m.
"""

import pickle
import torch
from torch.utils.data import TensorDataset, DataLoader
from RBM import RBM


class DBN:
    """
    Deep Belief Network with iterative training and optional sparsity penalty.
    """

    def __init__(
        self,
        visible_units,
        hidden_units,
        k=1,
        learning_rate=0.05,
        learning_rate_decay=False,
        initial_momentum=0.5,
        final_momentum=0.9,
        weight_decay=0.0002,
        weight_std=0.1,            # Matches MATLAB: vishid = 0.1 * randn
        xavier_init=False,
        sparsity_target_L3=0.05,   # Matches MATLAB: spars_factor = 0.05 on Layer 3
        sparsity_rate_L3=0.1,     # Matches MATLAB: epsilonhb = 0.1
        increase_to_cd_k=False,
        use_gpu=False,
    ):
        self.visible_units = visible_units
        self.hidden_units = hidden_units
        self.k = k
        self.learning_rate = learning_rate
        self.learning_rate_decay = learning_rate_decay
        self.initial_momentum = initial_momentum
        self.final_momentum = final_momentum
        self.weight_decay = weight_decay
        self.weight_std = weight_std
        self.xavier_init = xavier_init
        self.sparsity_target_L3 = sparsity_target_L3
        self.sparsity_rate_L3 = sparsity_rate_L3
        self.increase_to_cd_k = increase_to_cd_k
        self.use_gpu = use_gpu

        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )

        self.layer_sizes = [visible_units] + list(hidden_units)
        self.rbm_layers = []

        for i in range(len(hidden_units)):
            # Apply sparsity penalty to layer 3 (index 2), matching MATLAB deeptrain_GPU.m
            is_layer3 = (i == 2)
            sp_target = sparsity_target_L3 if is_layer3 else None
            sp_rate = sparsity_rate_L3 if is_layer3 else 0.0

            rbm = RBM(
                visible_units=self.layer_sizes[i],
                hidden_units=self.layer_sizes[i + 1],
                learning_rate=learning_rate,
                momentum=initial_momentum,
                weight_decay=weight_decay,
                weight_std=weight_std,
                xavier_init=xavier_init,
                sparsity_target=sp_target,
                sparsity_rate=sp_rate,
                use_gpu=use_gpu,
            )
            self.rbm_layers.append(rbm)

        self.num_layers = len(self.rbm_layers)

        print("Iterative DBN initialized:")
        print(f"  Architecture: {self.layer_sizes}")
        print(f"  Layers: {self.num_layers}")
        print(f"  Weight init std: {self.weight_std}")
        print(f"  Layer 3 Sparsity target: {self.sparsity_target_L3}")
        print(f"  CD-k: {self.k}")
        print(f"  Device: {self.device}")

    @torch.no_grad()
    def train_static(self, train_data, train_labels, num_epochs, batch_size):
        """
        Iterative training: all RBM layers are updated together in a single
        bottom-up pass per mini-batch.
        """
        print(f"\n{'='*60}")
        print("Starting ITERATIVE training")
        print(f"Epochs: {num_epochs}, Batch size: {batch_size}")
        print(f"{'='*60}\n")

        train_data = train_data.to(self.device).float()
        if train_data.dim() > 2:
            train_data = train_data.view(train_data.size(0), -1)

        n_samples = train_data.size(0)

        for epoch in range(num_epochs):
            epoch_losses = [0.0 for _ in range(self.num_layers)]
            num_batches = 0

            # Switch to final momentum after 5 epochs (Hinton 2010)
            if epoch == 5:
                for rbm in self.rbm_layers:
                    rbm.momentum = self.final_momentum
                print(f"Momentum updated to {self.final_momentum}")

            if self.learning_rate_decay and epoch > 0:
                decay_factor = 0.98
                for rbm in self.rbm_layers:
                    rbm.learning_rate *= decay_factor

            current_k = self.k
            perm = torch.randperm(n_samples, device=self.device)

            for start_idx in range(0, n_samples, batch_size):
                batch_idx = perm[start_idx : start_idx + batch_size]
                v = train_data[batch_idx]

                for layer_idx, rbm in enumerate(self.rbm_layers):
                    loss, h_prob_pos = rbm.contrastive_divergence(
                        v, k=current_k, return_hidden=True
                    )
                    epoch_losses[layer_idx] += loss
                    v = h_prob_pos

                num_batches += 1

            if epoch % 10 == 0 or epoch == num_epochs - 1:
                avg_losses = [l / max(1, num_batches) for l in epoch_losses]
                loss_str = ", ".join(
                    [f"L{i+1}: {loss:.4f}" for i, loss in enumerate(avg_losses)]
                )
                print(f"Epoch {epoch:3d}/{num_epochs}: {loss_str}")

        print(f"\n{'='*60}")
        print("Iterative training complete!")
        print(f"{'='*60}\n")

    @torch.no_grad()
    def forward(self, input_data):
        v = input_data.to(self.device).float()
        if v.dim() > 2:
            v = v.view(v.size(0), -1)

        for rbm in self.rbm_layers:
            h_prob, h_sample = rbm.to_hidden(v)
            v = h_prob

        return h_prob, h_sample

    @torch.no_grad()
    def reconstruct(self, input_data):
        v = input_data.to(self.device).float()
        if v.dim() > 2:
            v = v.view(v.size(0), -1)

        for rbm in self.rbm_layers:
            h_prob, _ = rbm.to_hidden(v)
            v = h_prob

        h = v
        for rbm in reversed(self.rbm_layers):
            v_prob, _ = rbm.to_visible(h)
            h = v_prob

        return v_prob

    def save(self, filepath):
        state = {
            "visible_units": self.visible_units,
            "hidden_units": self.hidden_units,
            "layer_sizes": self.layer_sizes,
            "k": self.k,
            "learning_rate": self.learning_rate,
            "learning_rate_decay": self.learning_rate_decay,
            "initial_momentum": self.initial_momentum,
            "final_momentum": self.final_momentum,
            "weight_decay": self.weight_decay,
            "weight_std": self.weight_std,
            "xavier_init": self.xavier_init,
            "sparsity_target_L3": self.sparsity_target_L3,
            "sparsity_rate_L3": self.sparsity_rate_L3,
            "use_gpu": self.use_gpu,
            "rbm_states": [
                {
                    "W": rbm.W.cpu().detach(),
                    "v_bias": rbm.v_bias.cpu().detach(),
                    "h_bias": rbm.h_bias.cpu().detach(),
                }
                for rbm in self.rbm_layers
            ],
        }
        with open(filepath, "wb") as f:
            pickle.dump(state, f)
        print(f"DBN saved to {filepath}")

    def load(self, filepath):
        try:
            with open(filepath, "rb") as f:
                state = pickle.load(f)
        except (pickle.UnpicklingError, EOFError):
            state = torch.load(filepath, map_location=self.device)

        for idx, rbm_state in enumerate(state["rbm_states"]):
            self.rbm_layers[idx].W.data = rbm_state["W"].to(self.device)
            self.rbm_layers[idx].v_bias.data = rbm_state["v_bias"].to(self.device)
            self.rbm_layers[idx].h_bias.data = rbm_state["h_bias"].to(self.device)

        print(f"DBN loaded from {filepath}")

    def __repr__(self):
        return (
            f"DBN(architecture={self.layer_sizes}, "
            f"k={self.k}, lr={self.learning_rate}, device={self.device})"
        )
