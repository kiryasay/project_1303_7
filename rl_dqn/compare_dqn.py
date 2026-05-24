from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare DQN improvements from Rainbow on two environments."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/dqn.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dqn_compare"))
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--env-id", action="append", dest="env_ids")
    parser.add_argument("--variant", action="append", dest="variants")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-progress-bar", action="store_true")
    return parser.parse_args()


def main() -> None:
    from rl_dqn.train_dqn import make_config, train_one
    from rl_dqn.utils import ensure_dir, load_yaml

    args = parse_args()
    raw = load_yaml(args.config)
    env_ids = args.env_ids or raw.get("compare", {}).get(
        "envs",
        ["LunarLander-v3", "MountainCar-v0"],
    )
    variants = args.variants or raw.get("compare", {}).get(
        "variants",
        ["dueling", "multi_step", "distributional"],
    )
    output_dir = ensure_dir(args.output_dir)
    summaries = []

    for env_id in env_ids:
        env_cfg = raw.get("envs", {}).get(env_id, {})
        for variant in variants:
            model_cfg = dict(raw.get("model", {}))
            model_cfg.update(env_cfg.get("model", {}))
            if args.device is not None:
                model_cfg["device"] = args.device
            config = make_config(model_cfg, variant)
            total_timesteps = int(
                args.total_timesteps
                or env_cfg.get("total_timesteps", raw.get("total_timesteps", 100_000))
            )
            summary = train_one(
                env_id=env_id,
                variant=variant,
                config=config,
                total_timesteps=total_timesteps,
                eval_freq=int(env_cfg.get("eval_freq", raw.get("eval_freq", 10_000))),
                eval_episodes=int(env_cfg.get("eval_episodes", raw.get("eval_episodes", 10))),
                output_dir=output_dir,
                progress_bar=not args.no_progress_bar,
            )
            summaries.append(summary)

    with (output_dir / "comparison.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, ensure_ascii=False, indent=2)

    write_comparison_csv(summaries, output_dir / "comparison.csv")

    try:
        save_plot(summaries, output_dir / "comparison.png", env_ids, variants)
    except ImportError:
        pass

    print(f"Saved comparison to {output_dir / 'comparison.csv'}")


def write_comparison_csv(summaries: list[dict], path: Path) -> None:
    fieldnames = [
        "env_id",
        "variant",
        "total_timesteps",
        "best_eval_mean_return",
        "final_eval_mean_return",
        "final_eval_success_rate",
        "best_model_path",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary.get(key, "") for key in fieldnames})


def save_plot(
    summaries: list[dict],
    path: Path,
    env_order: list[str] | None = None,
    variant_order: list[str] | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    envs = ordered_unique(env_order or [summary["env_id"] for summary in summaries])
    variants = ordered_unique(variant_order or [summary["variant"] for summary in summaries])
    values = {
        (summary["env_id"], summary["variant"]): summary["best_eval_mean_return"]
        for summary in summaries
    }
    colors = {
        "dueling": "#4c78a8",
        "multi_step": "#54a24b",
        "distributional": "#f58518",
    }
    markers = {
        "dueling": "o",
        "multi_step": "s",
        "distributional": "^",
    }

    fig, axes = plt.subplots(1, len(envs), figsize=(5.2 * len(envs), 4.8), squeeze=False)
    for ax, env in zip(axes[0], envs):
        env_values = [values.get((env, variant), 0.0) for variant in variants]
        positions = np.arange(len(variants))
        for position, variant, value in zip(positions, variants, env_values):
            ax.scatter(
                [position],
                [value],
                s=120,
                color=colors.get(variant, "#777777"),
                marker=markers.get(variant, "o"),
                edgecolor="white",
                linewidth=0.8,
                zorder=4,
            )
            ax.annotate(
                f"{value:.1f}",
                xy=(position, value),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(positions, variants)
        ax.set_xlim(-0.45, len(variants) - 0.55)
        if min(env_values) <= 0 <= max(env_values):
            ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_title(env)
        ax.set_ylabel("Best eval mean return")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelrotation=25)
        lower = min(env_values)
        upper = max(env_values)
        padding = max(10.0, (upper - lower) * 0.12)
        ax.set_ylim(lower - padding, upper + padding)

    fig.suptitle("DQN variants comparison by environment")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ordered_unique(items: list[str]) -> list[str]:
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result


if __name__ == "__main__":
    main()

