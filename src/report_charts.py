"""Matplotlib figures for the PDF reports, returned as PNG buffers."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.report_common import (INK_PRIMARY, INK_SECONDARY, AXIS_COLOR, BAND_COLOR, GRID_COLOR, style_axes,
                               natural_key)

DPI = 200


def _to_png(fig) -> io.BytesIO:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def _title(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK_PRIMARY, pad=14)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.5, color=INK_SECONDARY, va="bottom")


def strip_chart(title: str, subtitle: str, rows: list, x_label: str) -> tuple[io.BytesIO, float]:
    """Two panels sharing one row per series: trial means (left) and within-trial SDs (right).

    Each row dict: label, color, marker, offsets_cm (trial mean − reference), day_slot (−1..1 per
    trial, spreads days vertically within the row), sd_cm (s_i per trial), hollow (bool per trial),
    centre_cm, half_width_cm (bar around the centre), median_sd_cm.

    :return: (PNG buffer, height in inches)
    """
    height = max(1.9, 0.75 + 0.42 * len(rows))
    fig, (ax_m, ax_s) = plt.subplots(1, 2, figsize=(6.5, height), dpi=DPI, sharey=True,
                                     gridspec_kw={"width_ratios": [3, 2], "wspace": 0.08})
    fig.patch.set_facecolor("white")
    ys = np.arange(len(rows))[::-1]  # first row at the top
    x_extent, sd_max = 0.1, 0.1
    for y, row in zip(ys, rows):
        offsets, sd, hollow = (np.asarray(row[k], dtype=float) for k in ("offsets_cm", "sd_cm", "hollow"))
        hollow = hollow.astype(bool)
        jitter = y + 0.28 * np.asarray(row["day_slot"], dtype=float)
        for ax, xs in ((ax_m, offsets), (ax_s, sd)):
            ax.scatter(xs[~hollow], jitter[~hollow], s=11, marker=row["marker"], color=row["color"],
                       alpha=0.55, linewidths=0, zorder=2)
            if hollow.any():
                ax.scatter(xs[hollow], jitter[hollow], s=14, marker=row["marker"], facecolors="none",
                           edgecolors=row["color"], linewidths=0.8, zorder=3)
        if np.isfinite(row["centre_cm"]):
            hw = row["half_width_cm"] if np.isfinite(row["half_width_cm"]) else 0.0
            ax_m.errorbar([row["centre_cm"]], [y], xerr=[hw], fmt=row["marker"], color=row["color"],
                          markersize=7.5, markeredgecolor="white", markeredgewidth=1.0, ecolor=row["color"],
                          elinewidth=1.8, capsize=3.5, capthick=1.8, zorder=4)
            x_extent = max(x_extent, abs(row["centre_cm"]) + hw)
        if len(offsets):
            x_extent = max(x_extent, float(np.nanmax(np.abs(offsets))))
        if np.isfinite(row["median_sd_cm"]):
            ax_s.plot([row["median_sd_cm"]] * 2, [y - 0.38, y + 0.38], color=row["color"], linewidth=2.0,
                      solid_capstyle="round", zorder=4)
        if len(sd):
            sd_max = max(sd_max, float(np.nanmax(sd)))

    x_lim = x_extent * 1.1
    ax_m.set_xlim(-x_lim, x_lim)
    ax_m.xaxis.set_major_locator(plt.MaxNLocator(nbins=7, symmetric=True))
    ax_m.axvline(0, color=AXIS_COLOR, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax_s.set_xlim(0, sd_max * 1.1)
    ax_s.xaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    ax_m.set_yticks(ys)
    ax_m.set_yticklabels([r["label"] for r in rows], fontsize=7, color=INK_PRIMARY)
    ax_m.set_ylim(-0.6, len(rows) - 0.4)
    for ax in (ax_m, ax_s):
        style_axes(ax)
    ax_m.set_xlabel(x_label, fontsize=7.5, color=INK_SECONDARY)
    ax_s.set_xlabel("Within-trial SD $s_i$ (cm)", fontsize=7.5, color=INK_SECONDARY)
    _title(ax_m, title, subtitle)
    fig.subplots_adjust(left=_label_margin([r["label"] for r in rows]), right=0.98, top=1 - 0.55 / height,
                        bottom=0.42 / height + 0.05)
    return _to_png(fig), height


def _label_margin(labels: list, fig_width_in: float = 6.5) -> float:
    """Left margin (figure fraction) wide enough for the longest y tick label line at 7 pt."""
    longest = max((len(line) for label in labels for line in str(label).split("\n")), default=10)
    return min(0.4, (0.2 + 0.06 * longest) / fig_width_in)


def overview_chart(summary, lidars: list, styles: dict) -> tuple[io.BytesIO, float] | None:
    """Small multiples: run-to-run precision s_I (top) and median within-trial s_i (bottom) against
    nominal range, one column per target reflectivity, one line per lidar."""
    df = summary[summary["lidar_id"].astype(str).isin(lidars)].copy()
    df = df[df["nominal_range_m"].notna()]
    if df.empty:
        return None
    df["refl"] = df["reflectivity"].fillna(-1)
    refls = sorted(df["refl"].unique(), reverse=True)
    height = 4.6
    fig, axes = plt.subplots(2, len(refls), figsize=(6.5, height), dpi=DPI, sharex=True, sharey="row",
                             squeeze=False)
    fig.patch.set_facecolor("white")
    metrics = [("s_I_m", "Run-to-run $s_I$ (cm)"), ("within_sd_median_m", "Within-trial median $s_i$ (cm)")]
    for c, refl in enumerate(refls):
        for r, (col, label) in enumerate(metrics):
            ax = axes[r][c]
            for lidar in lidars:
                ldf = df[(df["refl"] == refl) & (df["lidar_id"].astype(str) == lidar)].sort_values("nominal_range_m")
                if ldf.empty:
                    continue
                st = styles[lidar]
                ax.plot(ldf["nominal_range_m"], ldf[col] * 100, color=st["color"], marker=st["marker"],
                        markersize=4.5, linewidth=1.6, markeredgecolor="white", markeredgewidth=0.6,
                        label=lidar)
            style_axes(ax, grid_axis="y")
            if r == 0:
                ax.set_title("unknown reflectivity" if refl < 0 else f"{refl * 100:.0f}% reflectivity targets",
                             fontsize=8, color=INK_PRIMARY, loc="left")
            if c == 0:
                ax.set_ylabel(label, fontsize=7.5, color=INK_SECONDARY)
            if r == 1:
                ax.set_xlabel("Nominal range (m)", fontsize=7.5, color=INK_SECONDARY)
    for row in axes:  # rows share y; set the floor once every panel is drawn
        row[0].set_ylim(0, max(ax.get_ylim()[1] for ax in row))
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes.flat:  # gather every lidar that appears in any panel
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = sorted(range(len(labels)), key=lambda i: lidars.index(labels[i]))
    legend = fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
                        ncol=min(4, len(labels)), frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _to_png(fig), height


def forest_chart(title: str, subtitle: str, rows: list, color: str) -> tuple[io.BytesIO, float]:
    """Mean shift per target with its 95 % CI over a grey band of ± baseline r.

    Each row dict: label, delta_cm, ci_low_cm, ci_high_cm, r_cm, significant (filled marker when the
    primary test is significant, hollow otherwise).
    """
    height = max(2.0, 0.85 + 0.27 * len(rows))
    fig, ax = plt.subplots(figsize=(6.5, height), dpi=DPI)
    fig.patch.set_facecolor("white")
    ys = np.arange(len(rows))[::-1]
    extent = 0.1
    for y, row in zip(ys, rows):
        if np.isfinite(row["r_cm"]):
            ax.barh(y, 2 * row["r_cm"], left=-row["r_cm"], height=0.62, color=BAND_COLOR, zorder=1)
            extent = max(extent, row["r_cm"])
        if not np.isfinite(row["delta_cm"]):
            continue
        ax.plot([row["ci_low_cm"], row["ci_high_cm"]], [y, y], color=color, linewidth=1.8,
                solid_capstyle="round", zorder=3)
        ax.plot([row["delta_cm"]], [y], marker="o", markersize=6.5, zorder=4, color=color,
                markerfacecolor=color if row["significant"] else "white", markeredgewidth=1.4)
        extent = max(extent, abs(row["ci_low_cm"]), abs(row["ci_high_cm"]))
    ax.axvline(0, color=AXIS_COLOR, linewidth=0.8, linestyle=(0, (2, 2)), zorder=2)
    lim = extent * 1.1
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=9, symmetric=True))
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=7, color=INK_PRIMARY)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    style_axes(ax)
    ax.set_xlabel("Mean shift Δ = changed − baseline (cm)", fontsize=7.5, color=INK_SECONDARY)
    _title(ax, title, subtitle)
    fig.subplots_adjust(left=_label_margin([r["label"] for r in rows]), right=0.98, top=1 - 0.55 / height,
                        bottom=0.42 / height + 0.05)
    return _to_png(fig), height


def day_slots(days, all_days: list) -> np.ndarray:
    """Vertical offset in [−1, 1] per trial so each acquisition day sits on its own sub-row."""
    order = sorted(all_days, key=natural_key)
    if len(order) <= 1:
        return np.zeros(len(days))
    index = {d: i for i, d in enumerate(order)}
    return np.array([2 * index.get(d, 0) / (len(order) - 1) - 1 for d in days])
