#!/usr/bin/env python3
"""Render the outcome-free FRTC library-compression audit figure.

Random-sublibrary bands are design percentiles, not confidence intervals.
All panels are drawn from CSV files produced by analyze_library_compression.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figure"
OUT.mkdir(exist_ok=True)

DEEP = "#213B63"
BLUE = "#3478C7"
TEAL = "#25877E"
GOLD = "#A87318"
PURPLE = "#6B5AA6"
ORANGE = "#D47A22"
GRAY = "#66707A"
LIGHT_GRAY = "#D9DEE4"
PALE_GRAY = "#F2F4F6"
BLACK = "#17212B"

FAMILIES = [
    "age",
    "radius",
    "gap",
    "no_ascent",
    "radius_or_no_ascent",
    "age_or_no_ascent",
    "age_and_no_ascent",
    "age_or_radius",
    "age_and_radius",
    "age_or_gap",
    "radius_or_gap",
]
LABELS = {
    "age": "age",
    "radius": "radius",
    "gap": "gap",
    "no_ascent": "no-ascent",
    "radius_or_no_ascent": "radius OR no-ascent",
    "age_or_no_ascent": "age OR no-ascent",
    "age_and_no_ascent": "age AND no-ascent",
    "age_or_radius": "age OR radius",
    "age_and_radius": "age AND radius",
    "age_or_gap": "age OR gap",
    "radius_or_gap": "radius OR gap",
}
GROUP = {
    "age": "atomic",
    "radius": "atomic",
    "gap": "atomic",
    "no_ascent": "atomic",
    "radius_or_no_ascent": "no-ascent logic",
    "age_or_no_ascent": "no-ascent logic",
    "age_and_no_ascent": "no-ascent logic",
    "age_or_radius": "age-radius logic",
    "age_and_radius": "age-radius logic",
    "age_or_gap": "gap logic",
    "radius_or_gap": "gap logic",
}
GROUP_COLOR = {
    "atomic": BLUE,
    "no-ascent logic": TEAL,
    "age-radius logic": PURPLE,
    "gap logic": ORANGE,
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6.2,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.4,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.7,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=8.2,
        fontweight="bold",
        va="top",
        ha="left",
        color=BLACK,
    )


def shade_family_groups(ax: mpl.axes.Axes) -> None:
    # Subtle blocks keep the family taxonomy visible without relying on colour.
    blocks = [(0, 3), (4, 6), (7, 8), (9, 10)]
    for i, (lo, hi) in enumerate(blocks):
        if i % 2 == 1:
            ax.axhspan(lo - 0.5, hi + 0.5, color=PALE_GRAY, zorder=0)
    for boundary in (3.5, 6.5, 8.5):
        ax.axhline(boundary, color=LIGHT_GRAY, lw=0.55, zorder=0)


def add_composition_panel(ax: mpl.axes.Axes, aggregate: pd.DataFrame) -> None:
    fine = aggregate[aggregate["level"].eq("fine")].set_index("family")
    y = np.arange(len(FAMILIES))
    values = np.array([fine.loc[name, "n_gates"] for name in FAMILIES], dtype=float)
    colors = [GROUP_COLOR[GROUP[name]] for name in FAMILIES]
    shade_family_groups(ax)
    ax.barh(y, values, height=0.60, color=colors, edgecolor="white", lw=0.3)
    for yi, value in zip(y, values):
        ax.text(value + 0.65, yi, f"{int(value)}", va="center", ha="left", fontsize=5.7)
    ax.set_yticks(y, [LABELS[name] for name in FAMILIES])
    ax.invert_yaxis()
    ax.set_xlim(0, 38)
    ax.set_xticks([0, 16, 32])
    ax.set_xlabel("Gates in frozen library")
    ax.set_title("Library composition", loc="left", pad=5, fontweight="bold")
    ax.grid(axis="x", color=LIGHT_GRAY, lw=0.5)
    panel_label(ax, "a")


def add_family_panel(
    ax: mpl.axes.Axes, aggregate: pd.DataFrame, map_level: pd.DataFrame
) -> None:
    fine = aggregate[aggregate["level"].eq("fine")].set_index("family")
    maps = map_level[map_level["level"].eq("fine")]
    y = np.arange(len(FAMILIES))
    shade_family_groups(ax)
    for yi, family in zip(y, FAMILIES):
        vals = maps.loc[maps["family"].eq(family), "suffix_dedup_gain"].to_numpy()
        if np.any(vals <= 0):
            raise ValueError("log-axis values must be strictly positive")
        jitter = ((((np.arange(len(vals)) * 37) % 101) / 100.0) - 0.5) * 0.38
        ax.scatter(
            vals,
            yi + jitter,
            s=3.3,
            color=GRAY,
            alpha=0.16,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
        q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        ax.plot([q25, q75], [yi, yi], color=BLACK, lw=1.15, zorder=3)
        ax.scatter([med], [yi], s=12, facecolor="white", edgecolor=BLACK, lw=0.65, zorder=4)
        pooled = float(fine.loc[family, "suffix_dedup_gain"])
        color = GROUP_COLOR[GROUP[family]]
        ax.scatter([pooled], [yi], s=18, marker="D", color=color, edgecolor="white", lw=0.3, zorder=5)
    ax.axvline(1, color=GRAY, lw=0.7, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.86, 20)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_yticks(y, [])
    ax.invert_yaxis()
    ax.set_xlabel("Suffix deduplication gain (×)")
    ax.set_title("Family-level compression", loc="left", pad=5, fontweight="bold")
    ax.grid(axis="x", which="major", color=LIGHT_GRAY, lw=0.5)
    handles = [
        Line2D([0], [0], marker="D", ls="", ms=4.0, color=DEEP, label="pooled"),
        Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor=BLACK,
               ls="-", lw=1.0, ms=3.5, color=BLACK, label="map median [IQR]"),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.085),
        ncols=2,
        frameon=False,
        handlelength=1.35,
        columnspacing=0.8,
        borderaxespad=0,
        labelspacing=0.2,
    )
    panel_label(ax, "b")


def add_random_panel(
    ax: mpl.axes.Axes, random_summary: pd.DataFrame, fixed: pd.DataFrame
) -> None:
    x = random_summary["gate_count"].to_numpy()
    direct_med = random_summary["direct_execution_compression_median"].to_numpy()
    direct_lo = random_summary["direct_execution_compression_p05"].to_numpy()
    direct_hi = random_summary["direct_execution_compression_p95"].to_numpy()
    suffix_med = random_summary["suffix_dedup_gain_median"].to_numpy()
    suffix_lo = random_summary["suffix_dedup_gain_p05"].to_numpy()
    suffix_hi = random_summary["suffix_dedup_gain_p95"].to_numpy()

    ax.fill_between(x, direct_lo, direct_hi, color=BLUE, alpha=0.16, lw=0)
    ax.plot(x, direct_med, color=BLUE, lw=1.5, marker="o", ms=3.0,
            label="direct / quotient executions")
    ax.fill_between(x, suffix_lo, suffix_hi, color=GOLD, alpha=0.15, lw=0)
    ax.plot(x, suffix_med, color=GOLD, lw=1.45, marker="s", ms=2.8,
            label="suffix deduplication")
    ax.scatter(
        fixed["gate_count"],
        fixed["direct_execution_compression"],
        s=16,
        marker="o",
        facecolor="white",
        edgecolor=BLUE,
        lw=0.8,
        label="fixed nested prefixes",
        zorder=4,
    )
    ax.axhline(1, color=GRAY, lw=0.7, ls="--")
    ax.set_xlim(8, 148)
    ax.set_ylim(0.7, 12.8)
    ax.set_xticks([12, 36, 72, 108, 144])
    ax.set_yticks([1, 3, 6, 9, 12])
    ax.set_xlabel("Gates in sublibrary (3 fallbacks each)")
    ax.set_ylabel("Compression / gain (×)")
    ax.set_title("Random-sublibrary sensitivity", loc="left", pad=5, fontweight="bold")
    ax.grid(axis="y", color=LIGHT_GRAY, lw=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=2.0, labelspacing=0.3)
    ax.text(
        0.98,
        0.04,
        "median and 5th–95th design percentiles\n1,000 draws per nonfull size",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.5,
        color=GRAY,
    )
    panel_label(ax, "c")


def add_timing_panel(ax: mpl.axes.Axes, timing: pd.DataFrame) -> None:
    policies = np.array(sorted(timing["policy_count"].unique()))
    x = np.arange(len(policies), dtype=float)
    offsets = {"shared_frtc_speedup": -0.08, "direct_frtc_speedup": 0.08}
    styles = {
        "shared_frtc_speedup": (TEAL, "s", "shared-prefix / FRTC"),
        "direct_frtc_speedup": (DEEP, "o", "direct / FRTC"),
    }
    for metric, (color, marker, label) in styles.items():
        medians = []
        for xi, count in zip(x, policies):
            vals = timing.loc[timing["policy_count"].eq(count), metric].to_numpy()
            jitter = ((((np.arange(len(vals)) * 5) % 11) / 10.0) - 0.5) * 0.05
            ax.scatter(
                xi + offsets[metric] + jitter,
                vals,
                s=11,
                marker=marker,
                facecolor="white",
                edgecolor=color,
                lw=0.65,
                alpha=0.82,
                zorder=2,
            )
            medians.append(float(np.median(vals)))
        ax.plot(x + offsets[metric], medians, color=color, lw=1.45, marker=marker,
                ms=3.2, label=label, zorder=3)
    edge = timing.groupby("policy_count", sort=True)["edge_ratio"].median().reindex(policies)
    for xi, ratio in zip(x, edge):
        ax.text(xi, 13.05, f"e={ratio:.3f}", ha="center", va="bottom", fontsize=5.5, color=GRAY)
    ax.axhline(1, color=GRAY, lw=0.7, ls="--")
    ax.set_xlim(-0.38, len(policies) - 0.62)
    ax.set_ylim(0.7, 13.8)
    ax.set_xticks(x, [str(int(v)) for v in policies])
    ax.set_yticks([1, 4, 7, 10, 13])
    ax.set_xlabel("Policies")
    ax.set_ylabel("Wall-clock speedup (×)")
    ax.set_title("Observed wall-clock scaling", loc="left", pad=5, fontweight="bold")
    ax.grid(axis="y", color=LIGHT_GRAY, lw=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.8, labelspacing=0.3)
    ax.text(0.98, 0.04, "8 maps; each point is one map", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5, color=GRAY)
    panel_label(ax, "d")


def save_accessibility_previews(png_path: Path) -> None:
    image = Image.open(png_path).convert("RGB")
    gray = image.convert("L").convert("RGB")
    gray.save(OUT / "library_compression_audit_grayscale.png")

    rgb = np.asarray(image, dtype=np.float32) / 255.0
    # Simple deuteranopia preview matrix for diagnostic viewing only.
    matrix = np.array(
        [[0.367, 0.861, -0.228], [0.280, 0.673, 0.047], [-0.012, 0.043, 0.969]],
        dtype=np.float32,
    )
    simulated = np.clip(rgb @ matrix.T, 0.0, 1.0)
    Image.fromarray(np.uint8(np.round(simulated * 255))).save(
        OUT / "library_compression_audit_deuteranopia.png"
    )


def main() -> None:
    configure_style()
    aggregate = pd.read_csv(ROOT / "family_aggregate.csv")
    map_level = pd.read_csv(ROOT / "family_map_level.csv")
    random_summary = pd.read_csv(ROOT / "random_sublibrary_summary.csv")
    fixed = pd.read_csv(ROOT / "fixed_prefix_scaling.csv")
    timing = pd.read_csv(ROOT / "engineering_map_scaling.csv")

    fig = plt.figure(figsize=(7.10, 4.90), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.145,
        right=0.985,
        bottom=0.105,
        top=0.955,
        width_ratios=[1.03, 1.38],
        height_ratios=[1.30, 1.00],
        wspace=0.30,
        hspace=0.40,
    )
    top = gs[0, :].subgridspec(1, 2, width_ratios=[1.03, 1.38], wspace=0.12)
    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    add_composition_panel(ax_a, aggregate)
    add_family_panel(ax_b, aggregate, map_level)
    add_random_panel(ax_c, random_summary, fixed)
    add_timing_panel(ax_d, timing)

    stem = OUT / "library_compression_audit"
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    save_accessibility_previews(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
