from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent


def draw(destination):
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.labelcolor": "#262625",
        }
    )
    accent = "#843F40"
    graphite = "#424240"

    fig, ax = plt.subplots(figsize=(3.38, 1.95), layout="constrained")
    x = [0, 0.1, 0.25, 0.5, 1.0]
    loss = np.array([0.0, 0.39, 0.89, 1.20, 1.50])
    lower = np.array([0.0, 0.09, 0.33, 0.60, 0.75])
    upper = np.array([0.0, 0.77, 1.58, 1.88, 2.39])
    ax.grid(axis="y", color="#E6E4E1", lw=0.6, zorder=0)
    ax.errorbar(
        x,
        loss,
        yerr=[loss - lower, upper - loss],
        color=accent,
        fmt="o-",
        lw=1.3,
        ms=4.0,
        capsize=2.8,
        elinewidth=1.0,
        label="Sampled overwrites (95% CI)",
        zorder=3,
    )
    mix = json.loads((P / "mpe_mixture.json").read_text())["summary"]
    ax.plot(
        x,
        [r[2] for r in mix],
        ls="--",
        marker="x",
        ms=4.6,
        mew=1.25,
        color=graphite,
        lw=1.15,
        label="Averaged overwrites",
        zorder=4,
    )
    ax.set(
        xlabel="Probability of overwriting private goal",
        ylabel="Intact audit loss",
        xlim=(-0.05, 1.06),
        ylim=(-0.10, 2.55),
    )
    ax.set_xticks(x, ["0", "0.10", "0.25", "0.50", "1"])
    ax.legend(loc="upper left", fontsize=6.8, frameon=False, labelspacing=0.25)
    fig.savefig(destination / "goal_sweep.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else P.parent / "figures")
