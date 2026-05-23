from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete
from tqdm import trange

from rl_dqn.algorithms import DQNAgent, DQNConfig, NStepBuffer
from rl_dqn.utils import ensure_dir, load_yaml


def make_config(raw: dict[str, Any], variant: str) -> DQNConfig:
    config = dict(raw)
    config["variant"] = variant
    config["hidden_sizes"] = tuple(config.get("hidden_sizes", (128, 128)))
    if variant == "multi_step":
        config.setdefault("n_steps", 3)
    if variant == "distributional":
        config.setdefault("atoms", 51)
        config.setdefault("v_min", -200.0)
        config.setdefault("v_max", 200.0)
    known = {field.name for field in DQNConfig.__dataclass_fields__.values()}
    extras = {key: value for key, value in config.items() if key not in known}
    filtered = {key: value for key, value in config.items() if key in known}
    filtered["extra"] = extras
    return DQNConfig(**filtered)


def evaluate(agent: DQNAgent, env_id: str, episodes: int, seed: int) -> dict[str, float]:
    env = gym.make(env_id)
    returns: list[float] = []
    lengths: list[int] = []
    successes = 0

    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            done = False
            total_reward = 0.0
            length = 0
            while not done:
                action = agent.act(np.asarray(obs, dtype=np.float32), greedy=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                length += 1
                done = terminated or truncated
            returns.append(total_reward)
            lengths.append(length)
            if env_id.startswith("LunarLander") and total_reward >= 200.0:
                successes += 1
            elif env_id.startswith("MountainCar") and total_reward > -200.0:
                successes += 1
    finally:
        env.close()

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": successes / max(1, episodes),
    }


def shape_training_reward(
    env_id: str,
    obs: np.ndarray,
    reward: float,
    next_obs: np.ndarray,
    terminated: bool,
    config: DQNConfig,
) -> float:
    mode = config.extra.get("reward_shaping")
    if mode != "mountain_car" or not env_id.startswith("MountainCar"):
        return reward

    velocity = float(next_obs[1])
    shaped = reward + 10.0 * abs(velocity)
    if terminated:
        shaped += 100.0
    return shaped


def train_one(
    env_id: str,
    variant: str,
    config: DQNConfig,
    total_timesteps: int,
    eval_freq: int,
    eval_episodes: int,
    output_dir: Path,
    progress_bar: bool = True,
) -> dict[str, Any]:
    env = gym.make(env_id)
    if not isinstance(env.observation_space, Box):
        raise TypeError(f"{env_id} must have a Box observation space")
    if not isinstance(env.action_space, Discrete):
        raise TypeError(f"{env_id} must have a Discrete action space")

    run_dir = ensure_dir(output_dir / env_id / variant)
    obs_dim = int(np.prod(env.observation_space.shape))
    agent = DQNAgent(obs_dim, int(env.action_space.n), config)
    n_step = NStepBuffer(config.n_steps, config.gamma)

    metrics_path = run_dir / "metrics.csv"
    best_model_path = run_dir / "best_model.pt"
    best_return = -float("inf")
    last_eval_metrics: dict[str, float] | None = None
    last_loss = float("nan")
    episode_return = 0.0
    episode_length = 0
    episode_idx = 0
    obs, _ = env.reset(seed=config.seed)
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "step",
                "episode",
                "episode_return",
                "episode_length",
                "eval_mean_return",
                "eval_std_return",
                "eval_mean_length",
                "eval_success_rate",
                "loss",
                "epsilon",
            ],
        )
        writer.writeheader()

        iterator = trange(1, total_timesteps + 1, disable=not progress_bar)
        for step in iterator:
            agent.total_steps = step
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)
            terminal = bool(terminated)
            episode_done = bool(terminated or truncated)
            episode_return += float(reward)
            episode_length += 1
            training_reward = shape_training_reward(
                env_id,
                obs,
                float(reward),
                next_obs,
                terminal,
                config,
            )

            for transition in n_step.append(
                obs,
                action,
                training_reward,
                next_obs,
                terminal,
                episode_done=episode_done,
            ):
                agent.replay.add(transition)

            update_info = agent.update()
            if update_info is not None:
                last_loss = update_info["loss"]

            obs = next_obs
            if episode_done:
                writer.writerow(
                    {
                        "step": step,
                        "episode": episode_idx,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "eval_mean_return": "",
                        "eval_std_return": "",
                        "eval_mean_length": "",
                        "eval_success_rate": "",
                        "loss": last_loss,
                        "epsilon": agent.epsilon(),
                    }
                )
                episode_idx += 1
                episode_return = 0.0
                episode_length = 0
                n_step.clear()
                obs, _ = env.reset(seed=config.seed + episode_idx)
                obs = np.asarray(obs, dtype=np.float32).reshape(-1)

            if step % eval_freq == 0 or step == total_timesteps:
                eval_metrics = evaluate(agent, env_id, eval_episodes, config.seed + 10_000 + step)
                last_eval_metrics = eval_metrics
                writer.writerow(
                    {
                        "step": step,
                        "episode": episode_idx,
                        "episode_return": "",
                        "episode_length": "",
                        "eval_mean_return": eval_metrics["mean_return"],
                        "eval_std_return": eval_metrics["std_return"],
                        "eval_mean_length": eval_metrics["mean_length"],
                        "eval_success_rate": eval_metrics["success_rate"],
                        "loss": last_loss,
                        "epsilon": agent.epsilon(),
                    }
                )
                if eval_metrics["mean_return"] > best_return:
                    best_return = eval_metrics["mean_return"]
                    agent.save(best_model_path)
                iterator.set_postfix(
                    env=env_id,
                    variant=variant,
                    eval_return=f"{eval_metrics['mean_return']:.1f}",
                )

    env.close()
    summary = {
        "env_id": env_id,
        "variant": variant,
        "total_timesteps": total_timesteps,
        "best_eval_mean_return": best_return,
        "final_eval_mean_return": (
            last_eval_metrics["mean_return"] if last_eval_metrics is not None else None
        ),
        "final_eval_std_return": (
            last_eval_metrics["std_return"] if last_eval_metrics is not None else None
        ),
        "final_eval_success_rate": (
            last_eval_metrics["success_rate"] if last_eval_metrics is not None else None
        ),
        "best_model_path": str(best_model_path),
        "config": asdict(config),
        "run_dir": str(run_dir),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DQN variants on Gymnasium classic-control tasks."
    )
    parser.add_argument("--env-id", default="LunarLander-v3")
    parser.add_argument(
        "--variant",
        choices=["dueling", "multi_step", "distributional"],
        default="dueling",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/dqn.yaml"))
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dqn"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-progress-bar", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_yaml(args.config)
    env_cfg = raw.get("envs", {}).get(args.env_id, {})
    model_cfg = dict(raw.get("model", {}))
    model_cfg.update(env_cfg.get("model", {}))
    if args.device is not None:
        model_cfg["device"] = args.device
    config = make_config(model_cfg, args.variant)
    total_timesteps = int(
        args.total_timesteps
        or env_cfg.get("total_timesteps", raw.get("total_timesteps", 100_000))
    )
    eval_freq = int(env_cfg.get("eval_freq", raw.get("eval_freq", 10_000)))
    eval_episodes = int(env_cfg.get("eval_episodes", raw.get("eval_episodes", 10)))
    summary = train_one(
        args.env_id,
        args.variant,
        config,
        total_timesteps,
        eval_freq,
        eval_episodes,
        args.output_dir,
        progress_bar=not args.no_progress_bar,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

