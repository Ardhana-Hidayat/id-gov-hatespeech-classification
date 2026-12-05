"""Generate publication-ready plots from the recorded IndoBERT tuning history."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "results" / "dl_indobert_10epoch_val_metrics.json"
FIGURES_DIR = ROOT / "docs" / "figures"


def main() -> None:
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)

    candidates = metrics.get("candidate_runs", [])
    if len(candidates) < 2:
        raise ValueError("Expected at least two candidate runs in the metrics JSON.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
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
        title="IndoBERT Training and Validation Loss — 10 Epochs",
        xlabel="Epoch",
        ylabel="Weighted Cross-Entropy Loss",
        xticks=range(1, 11),
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    loss_path = FIGURES_DIR / "fig10_indobert_10epoch_loss.png"
    fig.savefig(loss_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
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
            xticks=range(1, 11),
            ylim=(0.70, 1.0),
        )
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)

    axes[0].set_ylabel("Score")
    fig.suptitle("IndoBERT Validation Metrics — 10 Epochs", fontweight="bold")
    fig.tight_layout()
    metrics_path = FIGURES_DIR / "fig11_indobert_10epoch_metrics.png"
    fig.savefig(metrics_path, dpi=180)
    plt.close(fig)

    print(f"Saved: {loss_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
