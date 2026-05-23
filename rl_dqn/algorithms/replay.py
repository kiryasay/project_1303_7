from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    discount: float


class NStepBuffer:
    def __init__(self, n_steps: int, gamma: float) -> None:
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        self.n_steps = n_steps
        self.gamma = gamma
        self._items: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque()

    def append(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        episode_done: bool | None = None,
    ) -> list[Transition]:
        if episode_done is None:
            episode_done = done
        self._items.append((obs, action, reward, next_obs, done))
        ready: list[Transition] = []

        if len(self._items) >= self.n_steps:
            ready.append(self._build_transition())
            self._items.popleft()

        if episode_done:
            while self._items:
                ready.append(self._build_transition())
                self._items.popleft()

        return ready

    def clear(self) -> None:
        self._items.clear()

    def _build_transition(self) -> Transition:
        reward = 0.0
        discount = 1.0
        final_next_obs = self._items[0][3]
        final_done = False

        for step, (_, _, step_reward, step_next_obs, step_done) in enumerate(self._items):
            if step >= self.n_steps:
                break
            reward += discount * float(step_reward)
            final_next_obs = step_next_obs
            final_done = bool(step_done)
            if final_done:
                discount = 0.0
                break
            discount *= self.gamma

        first_obs, first_action, *_ = self._items[0]
        return Transition(
            first_obs,
            int(first_action),
            reward,
            final_next_obs,
            final_done,
            discount,
        )


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...], seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self._rng = np.random.default_rng(seed)
        self._pos = 0
        self._size = 0

    def add(self, transition: Transition) -> None:
        self.obs[self._pos] = transition.obs
        self.next_obs[self._pos] = transition.next_obs
        self.actions[self._pos] = transition.action
        self.rewards[self._pos] = transition.reward
        self.dones[self._pos] = float(transition.done)
        self.discounts[self._pos] = transition.discount
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self._size < batch_size:
            raise ValueError("not enough samples in replay buffer")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return {
            "obs": self.obs[indices],
            "next_obs": self.next_obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "dones": self.dones[indices],
            "discounts": self.discounts[indices],
        }

    def __len__(self) -> int:
        return self._size
