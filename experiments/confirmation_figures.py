"""Plot the independent gate confirmation block."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
    }
)
with np.load(root / "gate_confirmation_roots.npz") as z:
    track = np.flatnonzero(z["regret"] > 1e-10).item()
    values, seed = z["values"][track], z["seeds"][track]
prob = np.linspace(0.5, 0.8)
fig, ax = plt.subplots(figsize=(3.35, 2.12), layout="constrained")
for j, name, color in [(1, "Local", "#237079"), (2, "Fresh plan", "#ae482f")]:
    ax.plot(prob, (1 - prob) * values[0, j] + prob * values[1, j], label=name, color=color, lw=2)
ax.set(
    xlabel="Probability of high-failure mode",
    ylabel="Expected recovery utility",
    title=f"Only strict reversal among 128 tracks ({seed})",
    xticks=[0.5, 0.6, 0.7, 0.8],
    xticklabels=[".50 (prior)", ".60", ".70", ".80 (rejection)"],
)
ax.legend(frameon=False, fontsize=7)
fig.savefig(root / "gate_confirmation.pdf")
plt.close(fig)
