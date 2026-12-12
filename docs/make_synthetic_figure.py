"""Draw docs/synthetic.png: the patterns found by examples/synthetic.py and their held-out effects.

Run from the repository root: python docs/make_synthetic_figure.py (needs matplotlib).
"""
import runpy

import matplotlib.pyplot as plt
import numpy as np

import regresnaps

demo = runpy.run_path("examples/synthetic.py")
X, y, planted = demo["make_data"]()
params = dict(density_floor=0.01, hidden_dim=300, n_components=3, z_threshold=1.0, t_enc=0.3,
              lambda_c=50.0, epochs=40, warmup_epochs=10, weight_decay=1.0)
patterns = regresnaps.calibrate(X, y, regresnaps.mine(X, y, {"gap": params}, seeds=(0, 1), device="cpu"))
rows = patterns[:7]

PINK, BLUE = "#F48FB1", "#8FB3EC"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
                     "axes.linewidth": 0.8, "axes.edgecolor": "#333"})
fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
x = np.arange(len(rows))
for i, r in enumerate(rows):
    conj = len(r["features"]) > 1
    ax.bar(i, r["effect"], width=0.7, color=PINK if conj else BLUE)
    true = planted.get(tuple(r["features"]))
    if true is not None:
        ax.plot([i - 0.3, i + 0.3], [true, true], color="#333", linewidth=1.6)
    edge = max(abs(r["effect"]), abs(true) if true is not None else 0) * np.sign(r["effect"])
    ax.text(i, edge + (0.12 if r["effect"] >= 0 else -0.12), f"{r['effect']:+.2f}", ha="center",
            va="bottom" if r["effect"] >= 0 else "top", fontsize=8, fontweight="bold")
ax.axhline(0, color="#333", linewidth=0.8)
ax.set_xticks(x, [str(r["features"]) for r in rows], rotation=30, ha="right", fontsize=9)
ax.set_ylabel("held-out effect on y")
ax.set_ylim(-3.4, 3.9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#999", alpha=0.7)
ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=PINK), plt.Rectangle((0, 0), 1, 1, color=BLUE),
           plt.Line2D([0], [0], color="#333", linewidth=1.6)]
ax.legend(handles, ["mined pattern: conjunction", "mined pattern: one feature", "planted effect"], ncol=3, frameon=False,
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
fig.tight_layout()
fig.savefig("docs/synthetic.png", bbox_inches="tight")
print(np.round([r["effect"] for r in rows], 2))
