"""Build final test-set figures and summary tables for the EAS report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

with open(RES / "final_test_metrics_classical.json", encoding="utf-8") as f:
    classical = json.load(f)
with open(RES / "final_test_metrics_indobert.json", encoding="utf-8") as f:
    dl = json.load(f)


def acc(cm):
    return (cm["tn"] + cm["tp"]) / (cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"])


models = [
    ("Baseline\nLogReg + TF-IDF", classical["baseline"]["test"]),
    ("Advanced\nXGBoost + SVD", classical["advanced"]["test"]),
    ("Deep Learning\nIndoBERT", dl["test"]),
]
for name, m in models:
    m["accuracy"] = round(float(acc(m["confusion_matrix"])), 4)

# ------------------------------------------------------------------ summary csv
rows = []
for name, m in models:
    rows.append(
        {
            "model": name.replace("\n", " "),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "precision_hs": m["precision_hs"],
            "recall_hs": m["recall_hs"],
            "f1_hs": m["f1_hs"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "tn": m["confusion_matrix"]["tn"],
            "fp": m["confusion_matrix"]["fp"],
            "fn": m["confusion_matrix"]["fn"],
            "tp": m["confusion_matrix"]["tp"],
        }
    )
summary = pd.DataFrame(rows)
summary.to_csv(RES / "final_test_metrics_summary.csv", index=False)

# ------------------------------------------------------ comparison bar chart
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 140

metric_keys = [
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro F1"),
    ("precision_hs", "Precision HS"),
    ("recall_hs", "Recall HS"),
    ("f1_hs", "F1 HS"),
    ("roc_auc", "ROC-AUC"),
    ("pr_auc", "PR-AUC"),
]
labels = [name for name, _ in models]
colors = ["#4a7bb0", "#e07a5f", "#3d9970"]

fig, ax = plt.subplots(figsize=(12, 5.4))
x = np.arange(len(metric_keys))
width = 0.26
for i, (name, m) in enumerate(models):
    vals = [m[k] for k, _ in metric_keys]
    bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=colors[i])
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.006,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
        )

ax.set_xticks(x)
ax.set_xticklabels([label for _, label in metric_keys], rotation=15)
ax.set_ylim(0.70, 1.0)
ax.set_ylabel("Skor pada Test Set")
ax.set_title("Perbandingan Tiga Model pada Test Set (N = 1.952)", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG / "fig7_perbandingan_test.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------- confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, (name, m) in zip(axes, models):
    cm = m["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="Blues" if name.startswith("Baseline") else (
            "Oranges" if name.startswith("Advanced") else "Greens"
        ),
        ax=ax,
        cbar=False,
        xticklabels=["Non-HS (0)", "HS (1)"],
        yticklabels=["Non-HS (0)", "HS (1)"],
        annot_kws={"fontsize": 13},
    )
    ax.set_title(f"{name}\nMacro F1 = {m['macro_f1']:.4f}", fontweight="bold")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
plt.tight_layout()
plt.savefig(FIG / "fig8_confusion_matrix_test.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------ training history
hist = pd.DataFrame(dl["history"])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", lw=2, label="Train Loss")
axes[0].plot(hist["epoch"], hist["val_loss"], marker="s", lw=2, label="Validation Loss")
axes[0].set_title("Kurva Loss IndoBERT per Epoch (lr=3e-5)", fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].set_xticks(hist["epoch"])
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    hist["epoch"], hist["val_macro_f1"], marker="o", lw=2, color="#3d9970",
    label="Validation Macro F1",
)
axes[1].plot(
    hist["epoch"], hist["val_precision_hs"], marker="s", lw=2, color="#e07a5f",
    label="Validation Precision HS",
)
axes[1].plot(
    hist["epoch"], hist["val_recall_hs"], marker="^", lw=2, color="#4a7bb0",
    label="Validation Recall HS",
)
axes[1].axhline(0.85, color="red", linestyle="--", lw=1.2, label="Target 0.85")
axes[1].set_title("Metrik Validasi IndoBERT per Epoch", fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Skor")
axes[1].set_xticks(hist["epoch"])
axes[1].set_ylim(0.78, 0.92)
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(FIG / "fig9_training_history_indobert.png", bbox_inches="tight")
plt.close()

print(summary.to_string(index=False))
print("Saved fig7, fig8, fig9 and final_test_metrics_summary.csv")
