from __future__ import annotations

import torch
from torch import nn


def mlp(input_dim: int, hidden_sizes: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for hidden in hidden_sizes:
        layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
        previous = hidden
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        dueling: bool = False,
        atoms: int | None = None,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.atoms = atoms
        self.dueling = dueling
        output_width = atoms or 1

        if dueling:
            feature_layers: list[nn.Module] = []
            previous = obs_dim
            for hidden in hidden_sizes:
                feature_layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
                previous = hidden
            self.feature = nn.Sequential(*feature_layers) if feature_layers else nn.Identity()
            self.value = nn.Linear(previous, output_width)
            self.advantage = nn.Linear(previous, action_dim * output_width)
        else:
            self.net = mlp(obs_dim, hidden_sizes, action_dim * output_width)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        if self.dueling:
            features = self.feature(obs)
            value = self.value(features).view(-1, 1, self.atoms or 1)
            advantage = self.advantage(features).view(-1, self.action_dim, self.atoms or 1)
            output = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            output = self.net(obs).view(-1, self.action_dim, self.atoms or 1)

        if self.atoms is None:
            return output.squeeze(-1)
        return output

    def dist(self, obs: torch.Tensor) -> torch.Tensor:
        if self.atoms is None:
            raise RuntimeError("dist() is only available for distributional networks")
        return torch.softmax(self.logits(obs), dim=-1).clamp_min(1e-6)

    def q_values(self, obs: torch.Tensor, support: torch.Tensor | None = None) -> torch.Tensor:
        if self.atoms is None:
            return self.logits(obs)
        if support is None:
            raise ValueError("support is required for distributional q_values")
        return torch.sum(self.dist(obs) * support.view(1, 1, -1), dim=-1)
