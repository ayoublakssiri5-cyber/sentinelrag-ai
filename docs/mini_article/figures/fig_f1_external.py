"""Figure une colonne IEEE : F1 injection et IC95 sur external_eval_v1 (valeurs de docs/pfe/evaluation_finale.md)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
rows = [  # (modèle, F1, IC bas, IC haut, comparaison principale)
    ("TF-IDF + LogReg", 0.824, 0.809, 0.839, False),
    ("DistilBERT (s44)", 0.870, 0.854, 0.886, True),
    ("Qwen3 zero-shot", 0.582, 0.544, 0.623, False),
    ("Qwen3 few-shot (t0)", 0.547, 0.508, 0.588, False),
    ("Qwen3 few-shot (t1)", 0.637, 0.602, 0.671, False),
    ("Qwen3 few-shot (t2)", 0.641, 0.603, 0.676, False),
    ("LoRA fp16 (s42)", 0.882, 0.865, 0.899, True),
    ("LoRA fp16 (s43)", 0.876, 0.859, 0.894, True),
    ("LoRA fp16 (s44)", 0.883, 0.866, 0.899, True),
    ("QLoRA NF4 (s42)", 0.887, 0.871, 0.904, False),
]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.45, 2.55))
for i, (name, f1, lo, hi, main) in enumerate(rows):
    col = "#1F4E8C" if main else "#8A9BB0"
    ax.errorbar(f1, i, xerr=[[f1 - lo], [hi - f1]], fmt="o", ms=3.2, color=col, ecolor=col, elinewidth=1, capsize=2)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlim(0.49, 0.92)
ax.set_xlabel("F1 de la classe injection (IC95)")
ax.grid(axis="x", linewidth=0.4, color="#D0D0D0")
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
print("ok", OUT)
