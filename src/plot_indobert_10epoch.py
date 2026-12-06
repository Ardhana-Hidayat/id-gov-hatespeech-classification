"""Generate publication-ready plots from a recorded IndoBERT tuning history."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "results" / "dl_indobert_10epoch_val_metrics.json"
FIGURES_DIR = ROOT / "docs" / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=METRICS_PATH,
        help="JSON file containing candidate_runs and history.",
    )
    parser.add_argument(
        "--loss-output",
        type=Path,
        default=FIGURES_DIR / "fig10_indobert_10epoch_loss.png",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=FIGURES_DIR / "fig11_indobert_10epoch_metrics.png",
    )
    parser.add_argument(
        "--title-suffix",
        default="10 Epochs",
        help="Suffix appended to both figure titles.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.metrics_path.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)

    candidates = metrics.get("candidate_runs", [])
    if not candidates:
        raise ValueError("Expected at least one candidate run in the metrics JSON.")
    max_epoch = max(
        int(row["epoch"])
        for candidate in candidates
        for row in candidate["history"]
    )

    args.loss_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    colors = {2e-5: "#1f77b4", 3e-5: "#ff7f0e"}

    fig, axis = plt.subplots(figsize=(9, 5.5))
    for candidate in candidates:
        learning_rate = float(candidate["lr"])
        history = candidate["history"]
        epochs = [int(row["epoch"]) for row in history]
        color = colors.get(learning_rate)
        if color is None:
            color = f"C{len(colors)}"
            colors[learning_rate] = color

        axis.plot(
            epochs,
            [row["train_loss"] for row in history],
            color=color,
            linestyle="-",
            marker="o",
            label=f"Train Loss (lr={learning_rate:g})",
        )
        axis.plot(
            epochs,
            [row["val_loss"] for row in history],
            color=color,
            linestyle="--",
            marker="s",
            label=f"Validation Loss (lr={learning_rate:g})",
        )
        axis.axvline(
            int(candidate["best_epoch"]),
            color=color,
            linestyle=":",
            alpha=0.65,
            label=f"Best Macro F1 epoch (lr={learning_rate:g})",
        )

    axis.set(
        title=f"IndoBERT Training and Validation Loss — {args.title_suffix}",
        xlabel="Epoch",
        ylabel="Weighted Cross-Entropy Loss",
        xticks=range(1, max_epoch + 1),
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.loss_output, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(
        1,
        len(candidates),
        figsize=(6.5 * len(candidates), 5.5),
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    metric_fields = (
        ("val_macro_f1", "Validation Macro F1", "o"),
        ("val_prec_hs", "Precision HS", "s"),
        ("val_rec_hs", "Recall HS", "^"),
    )
    for axis, candidate in zip(axes, candidates):
        learning_rate = float(candidate["lr"])
        history = candidate["history"]
        epochs = [int(row["epoch"]) for row in history]

        for field, label, marker in metric_fields:
            axis.plot(
                epochs,
                [row[field] for row in history],
                marker=marker,
                linewidth=2,
                label=label,
            )

        axis.axhline(
            0.85,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Precision HS target (0.85)",
        )
        axis.axvline(
            int(candidate["best_epoch"]),
            color="gray",
            linestyle=":",
            label=f"Best Macro F1 (epoch {candidate['best_epoch']})",
        )
        axis.set(
            title=f"Validation Metrics (lr={learning_rate:g})",
            xlabel="Epoch",
            xticks=range(1, max_epoch + 1),
            ylim=(0.70, 1.0),
        )
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)

    axes[0].set_ylabel("Score")
    fig.suptitle(
        f"IndoBERT Validation Metrics — {args.title_suffix}",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(args.metrics_output, dpi=180)
    plt.close(fig)

    print(f"Saved: {args.loss_output}")
    print(f"Saved: {args.metrics_output}")


if __name__ == "__main__":
    main()
