from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl_dqn.algorithms.models import QNetwork
from rl_dqn.algorithms.replay import ReplayBuffer


@dataclass(slots=True)
class DQNConfig:
    variant: str = "dueling"
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_freq: int = 4
    target_update_freq: int = 1_000
    hidden_sizes: tuple[int, ...] = (128, 128)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    n_steps: int = 1
    atoms: int = 51
    v_min: float = -200.0
    v_max: float = 200.0
    seed: int = 0
    device: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_dueling(self) -> bool:
        return self.variant == "dueling"

    @property
    def is_distributional(self) -> bool:
        return self.variant == "distributional"


class DQNAgent:
    def __init__(self, obs_dim: int, action_dim: int, config: DQNConfig) -> None:
        if config.variant not in {"dueling", "multi_step", "distributional"}:
            raise ValueError("variant must be dueling, multi_step, or distributional")

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        device_name = (
            "cuda" if config.device == "auto" and torch.cuda.is_available() else config.device
        )
        if device_name == "auto":
            device_name = "cpu"
        self.device = torch.device(device_name)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        atoms = config.atoms if config.is_distributional else None
        self.online = QNetwork(
            obs_dim,
            action_dim,
            config.hidden_sizes,
            dueling=config.is_dueling,
            atoms=atoms,
        ).to(self.device)
        self.target = QNetwork(
            obs_dim,
            action_dim,
            config.hidden_sizes,
            dueling=config.is_dueling,
            atoms=atoms,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.replay = ReplayBuffer(config.buffer_size, (obs_dim,), seed=config.seed)
        self.total_steps = 0

        if config.is_distributional:
            self.support = torch.linspace(
                config.v_min,
                config.v_max,
                config.atoms,
                device=self.device,
            )
            self.delta_z = (config.v_max - config.v_min) / (config.atoms - 1)
        else:
            self.support = None
            self.delta_z = None

    def epsilon(self) -> float:
        fraction = min(1.0, self.total_steps / max(1, self.config.epsilon_decay_steps))
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start
        )

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.random() < self.epsilon():
            return int(np.random.randint(self.action_dim))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.online.q_values(obs_t, self.support)
        return int(torch.argmax(q_values, dim=1).item())

    def update(self) -> dict[str, float] | None:
        cfg = self.config
        if len(self.replay) < max(cfg.batch_size, cfg.learning_starts):
            return None
        if self.total_steps % cfg.train_freq != 0:
            return None

        batch = self.replay.sample(cfg.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        discounts = torch.as_tensor(batch["discounts"], dtype=torch.float32, device=self.device)

        if cfg.is_distributional:
            loss = self._distributional_loss(obs, actions, rewards, next_obs, discounts)
        else:
            loss = self._scalar_loss(obs, actions, rewards, next_obs, discounts)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        if self.total_steps % cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return {"loss": float(loss.detach().cpu().item()), "epsilon": self.epsilon()}

    def _scalar_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        discounts: torch.Tensor,
    ) -> torch.Tensor:
        q_values = self.online.q_values(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = torch.argmax(self.online.q_values(next_obs), dim=1)
            next_q = self.target.q_values(next_obs).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards + discounts * next_q
        return F.smooth_l1_loss(q_values, target)

    def _distributional_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        discounts: torch.Tensor,
    ) -> torch.Tensor:
        if self.support is None or self.delta_z is None:
            raise RuntimeError("distributional support is not initialized")

        logits = self.online.logits(obs)
        chosen_logits = logits[torch.arange(obs.size(0), device=self.device), actions]

        with torch.no_grad():
            next_actions = torch.argmax(self.online.q_values(next_obs, self.support), dim=1)
            next_dist = self.target.dist(next_obs)
            next_dist = next_dist[torch.arange(obs.size(0), device=self.device), next_actions]
            target_dist = self._project_distribution(rewards, discounts, next_dist)

        log_probs = F.log_softmax(chosen_logits, dim=-1)
        return -(target_dist * log_probs).sum(dim=1).mean()

    def _project_distribution(
        self,
        rewards: torch.Tensor,
        discounts: torch.Tensor,
        next_dist: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        assert self.support is not None and self.delta_z is not None
        batch_size = rewards.size(0)
        target_z = rewards.unsqueeze(1) + discounts.unsqueeze(1) * self.support.view(1, -1)
        target_z = target_z.clamp(cfg.v_min, cfg.v_max)
        b = (target_z - cfg.v_min) / self.delta_z
        lower = b.floor().long()
        upper = b.ceil().long()

        projection = torch.zeros(batch_size, cfg.atoms, device=self.device)
        offset = torch.arange(batch_size, device=self.device).unsqueeze(1) * cfg.atoms
        flat_projection = projection.view(-1)

        flat_projection.index_add_(
            0,
            (lower + offset).view(-1),
            (next_dist * (upper.float() - b)).view(-1),
        )
        flat_projection.index_add_(
            0,
            (upper + offset).view(-1),
            (next_dist * (b - lower.float())).view(-1),
        )

        equal = lower == upper
        if equal.any():
            flat_projection.index_add_(
                0,
                lower[equal] + offset.expand_as(lower)[equal],
                next_dist[equal],
            )
        return projection

    def save(self, path: str | Path) -> None:
        payload = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "config": self.config,
            "online_state_dict": self.online.state_dict(),
            "target_state_dict": self.target.state_dict(),
            "total_steps": self.total_steps,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "DQNAgent":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        config: DQNConfig = payload["config"]
        config.device = device
        agent = cls(payload["obs_dim"], payload["action_dim"], config)
        agent.online.load_state_dict(payload["online_state_dict"])
        agent.target.load_state_dict(payload["target_state_dict"])
        agent.total_steps = int(payload.get("total_steps", 0))
        return agent

