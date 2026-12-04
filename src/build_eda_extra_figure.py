"""Build the extra EDA figure used in section 4.4 of the final report."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(ROOT / "data" / "processed" / "train.csv", keep_default_na=False)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 140

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

# Panel 1: top-15 words per class
for ax, label, color, title in [
    (axes[0], 0, "#2e8b57", "Non-Hate Speech (HS=0)"),
    (axes[1], 1, "#c0392b", "Hate Speech (HS=1)"),
]:
    tokens = " ".join(train.loc[train["HS"] == label, "text_clean_lexical"]).split()
    top = Counter(tokens).most_common(15)
    words = [w for w, _ in top][::-1]
    counts = [c for _, c in top][::-1]
    ax.barh(words, counts, color=color, alpha=0.85)
    ax.set_title(f"15 Kata Teratas — {title}", fontweight="bold")
    ax.set_xlabel("Frekuensi pada Train Set")
    for y, value in enumerate(counts):
        ax.text(value + max(counts) * 0.01, y, f"{value:,}", va="center", fontsize=8)

fig.suptitle(
    "Kata Dominan per Kelas (Train Set, N=9.105; stopword umum dibuang)",
    fontweight="bold",
    fontsize=13,
    y=1.02,
)
plt.tight_layout()
out = FIG_DIR / "fig6_eda_kata_dominan.png"
plt.savefig(out, bbox_inches="tight")
plt.close()

# Panel 2: length distribution by class (separate figure for readability)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for label, color, name in [
    (0, "#2e8b57", "Non-Hate Speech (0)"),
    (1, "#c0392b", "Hate Speech (1)"),
]:
    sns.kdeplot(
        train.loc[train["HS"] == label, "char_length"],
        fill=True,
        alpha=0.35,
        color=color,
        label=name,
        ax=ax,
        clip=(0, 400),
    )
ax.set_xlim(0, 400)
ax.set_xlabel("Panjang karakter cuitan")
ax.set_ylabel("Kepadatan")
ax.set_title("Distribusi Panjang Teks per Kelas (Train Set)", fontweight="bold")
ax.legend()
plt.tight_layout()
out2 = FIG_DIR / "fig6b_eda_panjang_teks.png"
plt.savefig(out2, bbox_inches="tight")
plt.close()

print(f"Saved {out} and {out2}")
