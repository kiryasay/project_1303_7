from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rl_dqn.compare_dqn import save_plot, write_comparison_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild comparison artifacts from existing metrics.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/dqn_compare"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = rebuild_summaries(args.runs_dir)
    env_order = ordered_existing(["LunarLander-v3", "MountainCar-v0"], summaries, "env_id")
    variant_order = ordered_existing(["dueling", "multi_step", "distributional"], summaries, "variant")

    with (args.runs_dir / "comparison.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, ensure_ascii=False, indent=2)
    write_comparison_csv(summaries, args.runs_dir / "comparison.csv")
    save_plot(summaries, args.runs_dir / "comparison.png", env_order, variant_order)
    save_learning_curves(args.runs_dir, env_order, variant_order)
    write_markdown_report(summaries, args.runs_dir / "results_report.md")
    print(f"Rebuilt report artifacts in {args.runs_dir}")


def rebuild_summaries(runs_dir: Path) -> list[dict]:
    summaries: list[dict] = []
    for metrics_path in sorted(runs_dir.glob("*/*/metrics.csv")):
        env_id = metrics_path.parents[1].name
        variant = metrics_path.parent.name
        eval_rows = read_eval_rows(metrics_path)
        if not eval_rows:
            continue
        best = max(eval_rows, key=lambda row: row["eval_mean_return"])
        final = eval_rows[-1]
        summary_path = metrics_path.with_name("summary.json")
        total_timesteps = int(final["step"])
        if summary_path.exists():
            with summary_path.open("r", encoding="utf-8") as file:
                existing = json.load(file)
            total_timesteps = int(existing.get("total_timesteps", total_timesteps))
        summaries.append(
            {
                "env_id": env_id,
                "variant": variant,
                "total_timesteps": total_timesteps,
                "best_eval_mean_return": best["eval_mean_return"],
                "final_eval_mean_return": final["eval_mean_return"],
                "final_eval_std_return": final["eval_std_return"],
                "final_eval_success_rate": final["eval_success_rate"],
                "best_model_path": str(metrics_path.with_name("best_model.pt")).replace("\\", "/"),
                "run_dir": str(metrics_path.parent).replace("\\", "/"),
            }
        )
    return sort_summaries(summaries)


def read_eval_rows(metrics_path: Path) -> list[dict[str, float]]:
    rows = []
    with metrics_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if not row.get("eval_mean_return"):
                continue
            rows.append(
                {
                    "step": float(row["step"]),
                    "eval_mean_return": float(row["eval_mean_return"]),
                    "eval_std_return": float(row["eval_std_return"]),
                    "eval_success_rate": float(row["eval_success_rate"]),
                }
            )
    return rows


def write_markdown_report(summaries: list[dict], path: Path) -> None:
    lines = [
        "| Environment | Variant | Best eval return | Final eval return | Final success rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in summaries:
        lines.append(
            "| {env} | {variant} | {best:.2f} | {final:.2f} | {success:.2f} |".format(
                env=item["env_id"],
                variant=item["variant"],
                best=item["best_eval_mean_return"],
                final=item["final_eval_mean_return"],
                success=item["final_eval_success_rate"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ordered_existing(preferred: list[str], summaries: list[dict], key: str) -> list[str]:
    present = {item[key] for item in summaries}
    ordered = [item for item in preferred if item in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def sort_summaries(summaries: list[dict]) -> list[dict]:
    env_order = ["LunarLander-v3", "MountainCar-v0"]
    variant_order = ["dueling", "multi_step", "distributional"]
    return sorted(
        summaries,
        key=lambda item: (
            env_order.index(item["env_id"]) if item["env_id"] in env_order else len(env_order),
            variant_order.index(item["variant"])
            if item["variant"] in variant_order
            else len(variant_order),
        ),
    )


def save_learning_curves(runs_dir: Path, env_order: list[str], variant_order: list[str]) -> None:
    import matplotlib.pyplot as plt

    colors = {
        "dueling": "#4c78a8",
        "multi_step": "#54a24b",
        "distributional": "#f58518",
    }
    line_styles = {
        "dueling": "-",
        "multi_step": "-",
        "distributional": "--",
    }
    markers = {
        "dueling": "o",
        "multi_step": "s",
        "distributional": "^",
    }
    fig, axes = plt.subplots(1, len(env_order), figsize=(5.2 * len(env_order), 4.8), squeeze=False)
    for ax, env_id in zip(axes[0], env_order):
        for variant in variant_order:
            metrics_path = runs_dir / env_id / variant / "metrics.csv"
            if not metrics_path.exists():
                continue
            rows = read_eval_rows(metrics_path)
            if not rows:
                continue
            ax.plot(
                [row["step"] for row in rows],
                [row["eval_mean_return"] for row in rows],
                marker=markers.get(variant, "o"),
                linestyle=line_styles.get(variant, "-"),
                linewidth=1.7,
                markersize=4,
                label=variant,
                color=colors.get(variant),
                alpha=0.9,
            )
        ax.set_title(env_id)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Eval mean return")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("DQN evaluation curves")
    fig.tight_layout()
    fig.savefig(runs_dir / "learning_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

