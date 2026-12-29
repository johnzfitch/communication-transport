#!/usr/bin/env python3
"""Rebuild Figures 2--6 from the published Parquet tables.

The figures use the data register supplied by etch-and-sketch. They are sized
at their final manuscript width, preserve structural zeros as zeros, distinguish
ridge rows from intervention units, and report surrogate ranks rather than
standardized distances from twelve draws.

Run:

    python3 make_figures.py --repo /path/to/communication-transport \
        --out figures --kit-python /path/to/etch-and-sketch/python
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

from reconcile import has_compact_angle

MODELS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "gpt2"]
SHORT = {
    "EleutherAI/pythia-70m": "pythia-70m",
    "EleutherAI/pythia-160m": "pythia-160m",
    "gpt2": "gpt2",
}
MARK = {
    "EleutherAI/pythia-70m": "o",
    "EleutherAI/pythia-160m": "s",
    "gpt2": "^",
}


def setup_style(kit_python: str | None):
    """Load the etch-and-sketch Matplotlib register and return its saver."""
    if kit_python and os.path.isdir(kit_python):
        sys.path.insert(0, kit_python)
    try:
        from es_figure import es_save, es_style  # type: ignore

        es_style()
    except Exception:  # pragma: no cover - only for a kit-free checkout
        import matplotlib as mpl

        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 9.0,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "figure.dpi": 150,
            }
        )

        def es_save(fig, path, **kw):
            fig.savefig(path, bbox_inches="tight", facecolor="white", **kw)
            return path

    import matplotlib as mpl
    from matplotlib import font_manager

    if kit_python:
        font_dir = os.path.join(os.path.dirname(os.path.abspath(kit_python)), "fonts", "libertinus")
        font_files = [
            "LibertinusSerif-Regular.otf",
            "LibertinusSerif-Italic.otf",
            "LibertinusSerif-Bold.otf",
            "LibertinusSerif-BoldItalic.otf",
        ]
        for filename in font_files:
            path = os.path.join(font_dir, filename)
            if os.path.isfile(path):
                font_manager.fontManager.addfont(path)
        regular = os.path.join(font_dir, "LibertinusSerif-Regular.otf")
        if os.path.isfile(regular):
            body_font = font_manager.FontProperties(fname=regular).get_name()
            mpl.rcParams.update(
                {
                    "font.family": body_font,
                    "font.serif": [body_font],
                    "mathtext.fontset": "custom",
                    "mathtext.rm": body_font,
                    "mathtext.it": f"{body_font}:italic",
                    "mathtext.bf": f"{body_font}:bold",
                    "mathtext.cal": body_font,
                    "mathtext.sf": body_font,
                    "mathtext.tt": body_font,
                }
            )

    # Keep the vector PDFs free of Type 3 fonts even on the fallback path.
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
            "axes.titlepad": 5.0,
        }
    )
    return es_save


def palette():
    import matplotlib as mpl

    colors = mpl.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if len(colors) < 6:
        colors = ["#4A6E8A", "#C97D2C", "#4A6B4F", "#8C3A3A", "#6A7986", "#2C3E50"]
    return colors


def finish(fig, path, es_save):
    import matplotlib.pyplot as plt

    result = es_save(fig, path)
    plt.close(fig)
    return result


# ---------------------------------------------------------------------------
# FIG. 2  baseline Gibbs--Hessian typing
# ---------------------------------------------------------------------------
def fig_typing(repo, out, es_save):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    ht = pd.read_parquet(os.path.join(repo, "hessian_typing.parquet"))
    col = palette()
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 3.18), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # State the structural type without plotting exact zeros on a log floor.
    ax = axes[0]
    ax.set_axis_off()
    rows = [
        ("sign_flip", "sign flip"),
        ("spectrum_flattening", "spectrum flattening"),
        ("plane_deletion", "plane deletion"),
    ]
    fills = {
        ("sign_flip", "spectral"): "#ECEBE6",
        ("sign_flip", "frame"): "#ECEBE6",
        ("spectrum_flattening", "spectral"): "#DCE7EE",
        ("spectrum_flattening", "frame"): "#F3EEE7",
        ("plane_deletion", "spectral"): "#DCE7EE",
        ("plane_deletion", "frame"): "#DDE8DE",
    }
    ax.text(0.60, 2.72, "spectral energy", ha="center", va="bottom", fontsize=7.4)
    ax.text(1.60, 2.72, "frame energy", ha="center", va="bottom", fontsize=7.4)
    for y, (kind, label) in zip([2, 1, 0], rows):
        g = ht[ht.intervention == kind]
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=7.2)
        if kind == "sign_flip":
            values = {"spectral": "0 exactly", "frame": "0 exactly"}
        elif kind == "spectrum_flattening":
            values = {
                "spectral": (
                    f"median {g.gibbs_spectral_energy.median():.3f}\n"
                    f"range {g.gibbs_spectral_energy.min():.3f}--{g.gibbs_spectral_energy.max():.2f}"
                ),
                "frame": f"median {g.gibbs_frame_energy.median():.1e}\nnumerical zero",
            }
        else:
            values = {
                "spectral": (
                    f"median {g.gibbs_spectral_energy.median():.3f}\n"
                    f"range {g.gibbs_spectral_energy.min():.1e}--{g.gibbs_spectral_energy.max():.1f}"
                ),
                "frame": (
                    f"median {g.gibbs_frame_energy.median():.3f}\n"
                    f"range {g.gibbs_frame_energy.min():.3f}--{g.gibbs_frame_energy.max():.1f}"
                ),
            }
        for x, component in [(0.60, "spectral"), (1.60, "frame")]:
            patch = FancyBboxPatch(
                (x - 0.42, y - 0.31),
                0.84,
                0.62,
                boxstyle="round,pad=0.025,rounding_size=0.035",
                facecolor=fills[(kind, component)],
                edgecolor="0.62",
                linewidth=0.55,
            )
            ax.add_patch(patch)
            ax.text(x, y, values[component], ha="center", va="center", fontsize=6.4, linespacing=1.12)
    ax.set_xlim(-0.55, 2.10)
    ax.set_ylim(-0.55, 2.98)
    ax.set_title("(a) the vertical/horizontal typing", fontsize=8.4)

    # Collapse ridge rows to one median per deletion unit before plotting.
    ax = axes[1]
    deletions = (
        ht[ht.intervention == "plane_deletion"]
        .groupby(["model", "target"], as_index=False)[["gibbs_spectral_energy", "gibbs_frame_energy"]]
        .median()
    )
    for i, model in enumerate(MODELS):
        g = deletions[deletions.model == model]
        ax.scatter(
            g.gibbs_spectral_energy,
            g.gibbs_frame_energy,
            s=17,
            color=col[i],
            marker=MARK[model],
            alpha=0.70,
            edgecolor="white",
            linewidth=0.25,
            label=f"{SHORT[model]} ({len(g)})",
        )
    lo = min(deletions.gibbs_spectral_energy.min(), deletions.gibbs_frame_energy.min()) * 0.70
    hi = max(deletions.gibbs_spectral_energy.max(), deletions.gibbs_frame_energy.max()) * 1.35
    ax.plot([lo, hi], [lo, hi], color="0.45", lw=0.75, ls="--")
    dominant = int((deletions.gibbs_frame_energy > deletions.gibbs_spectral_energy).sum())
    ax.text(
        0.03,
        0.97,
        f"frame > spectral in {dominant}/{len(deletions)} units",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("spectral energy")
    ax.set_ylabel("frame energy")
    ax.set_title("(b) plane deletions carry both", fontsize=8.4)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.3)

    fig.tight_layout(pad=0.55, w_pad=1.15)
    return finish(fig, os.path.join(out, "fig_typing.pdf"), es_save)


# ---------------------------------------------------------------------------
# FIG. 3  causal double dissociation
# ---------------------------------------------------------------------------
def fig_dissociation(repo, out, es_save):
    import matplotlib.pyplot as plt

    iv = pd.read_parquet(os.path.join(repo, "interventions.parquet"))
    col = palette()
    sf = iv[iv.intervention == "sign_flip"].copy()
    fl = iv[iv.intervention == "spectrum_flattening"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.86))

    ax = axes[0]
    ax.scatter(
        sf.operator_orientation_change,
        100.0 * sf.fraction_gain_destroyed,
        s=21,
        marker="D",
        color=col[1],
        alpha=0.76,
        edgecolor="white",
        linewidth=0.3,
        label="sign flip",
    )
    ax.scatter(
        fl.operator_change,
        100.0 * fl.fraction_gain_destroyed,
        s=19,
        marker="o",
        color=col[0],
        alpha=0.76,
        edgecolor="white",
        linewidth=0.3,
        label="spectrum flattening",
    )
    ax.axhline(0.0, color="0.55", lw=0.65)
    # Fixed-Gram moves of the December 2026 rerun (Pythia heads only), kept next to
    # this script; they are not in the pinned repository.
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gauge-rotary-2026-12-22", "raw")
    arm = pd.concat([pd.read_csv(os.path.join(here, m, "fibre_arm.csv")).assign(model=m)
                     for m in ("pythia-70m", "pythia-160m")])
    move = arm[arm.kind.str.startswith("rotation") | (arm.kind == "signs_matched")]
    move = move.groupby(["model", "target", "kind"])[["displacement", "damage"]].mean()
    ax.scatter(
        move.displacement,
        100.0 * move.damage,
        s=11,
        marker="^",
        color=col[2],
        alpha=0.7,
        edgecolor="white",
        linewidth=0.2,
        label="writer Gram fixed",
    )
    top = sf.loc[sf.fraction_gain_destroyed.idxmax()]
    ax.annotate(
        f"{SHORT[top.model]} {top.target}: {100 * top.fraction_gain_destroyed:.1f}%",
        (top.operator_orientation_change, 100 * top.fraction_gain_destroyed),
        xytext=(-5, -17),
        textcoords="offset points",
        ha="right",
        fontsize=6.7,
        arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "0.5"},
    )
    ax.set_xlim(0.0, 2.10)
    ax.set_ylim(-15, 101)
    ax.set_xlabel("relative operator displacement")
    ax.set_ylabel("induction gain destroyed (%)")
    ax.set_title("(a) damage against the size of the move", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.6, loc="upper left", handletextpad=0.35)

    ax = axes[1]
    ax.scatter(
        np.zeros(len(sf)),
        100.0 * sf.fraction_gain_destroyed,
        s=21,
        marker="D",
        color=col[1],
        alpha=0.76,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.scatter(
        100.0 * fl.scalar_coupling_change,
        100.0 * fl.fraction_gain_destroyed,
        s=19,
        marker="o",
        color=col[0],
        alpha=0.76,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.axvline(0.0, color="0.45", lw=0.75, ls="--")
    ax.axhline(0.0, color="0.55", lw=0.65)
    row = sf[(sf.model == "gpt2") & (sf.target == "L4H11")].iloc[0]
    ax.annotate(
        f"gpt2 L4H11: {100 * row.fraction_gain_destroyed:.1f}%\nat zero coupling change",
        (0.0, 100 * row.fraction_gain_destroyed),
        xytext=(12, 3),
        textcoords="offset points",
        fontsize=6.7,
        arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "0.5"},
    )
    ax.set_xlim(-2.0, 34.0)
    ax.set_ylim(-15, 101)
    ax.set_xlabel("outgoing coupling change (%)")
    ax.set_ylabel("induction gain destroyed (%)")
    ax.set_title("(b) scalar change and causal damage dissociate", fontsize=8.2)

    fig.tight_layout(pad=0.55, w_pad=1.15)
    return finish(fig, os.path.join(out, "fig_dissociation.pdf"), es_save)


# ---------------------------------------------------------------------------
# FIG. 4  path coherence against full-pipeline surrogates
# ---------------------------------------------------------------------------
def fig_triangles(repo, out, es_save):
    import matplotlib.pyplot as plt

    table = pd.read_parquet(os.path.join(repo, "triangles.parquet"))
    col = palette()
    real = table[
        (table.row_kind == "v_triangle")
        & (table.ridge_value == 1.0e-9)
        & (table.polar_method == "ridge")
    ]
    surrogate = table[table.row_kind == "v_triangle_surrogate"]
    summary = table[table.row_kind == "triangle_surrogate_summary"]
    models = ["EleutherAI/pythia-160m", "gpt2"]
    statistics = [
        ("compact_holonomy_per_support_dim", "compact holonomy / support dimension"),
        ("order_reversal_difference", "order-reversal difference"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.72), sharey=True)
    rng = np.random.default_rng(8)

    for panel, (ax, (stat, title)) in enumerate(zip(axes, statistics)):
        for y, model in enumerate(models):
            r = real[real.model == model][stat].dropna().to_numpy(dtype=float)
            s = (
                surrogate[surrogate.model == model]
                .groupby("surrogate_draw")[stat]
                .median()
                .dropna()
                .to_numpy(dtype=float)
            )
            ax.scatter(
                r,
                y + rng.uniform(-0.13, 0.13, len(r)),
                s=7,
                color=col[0],
                alpha=0.30,
                edgecolor="none",
                zorder=2,
            )
            ax.scatter(s, np.full(len(s), y + 0.25), marker="|", s=36, color=col[1], zorder=3)
            median = float(np.median(r))
            ax.scatter([median], [y], marker="D", s=34, color="black", edgecolor="white", linewidth=0.35, zorder=4)
            row = summary[(summary.model == model) & (summary.statistic == stat)].iloc[0]
            gap = 100.0 * (float(np.min(s)) - median) / float(np.min(s))
            ax.text(
                0.985,
                y + 0.42,
                f"{int(row.surrogate_draw_medians_below_real)}/{int(row.surrogate_draws)} below; gap to range {gap:.1f}%",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.4,
            )
        ax.set_title(f"({chr(97 + panel)}) {title}", fontsize=8.2)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.45)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["pythia-160m", "gpt2"])
    axes[0].set_ylim(-0.40, 1.58)
    fig.text(
        0.5,
        0.01,
        "small points: real triples    diamond: real median    ticks: 12 surrogate-draw medians",
        ha="center",
        fontsize=6.4,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 1], pad=0.55, w_pad=1.2)
    return finish(fig, os.path.join(out, "fig_triangles.pdf"), es_save)


# ---------------------------------------------------------------------------
# FIG. 5  algebra-identification negative and calibration
# ---------------------------------------------------------------------------
def fig_closure(repo, out, es_save):
    import matplotlib.pyplot as plt

    table = pd.read_parquet(os.path.join(repo, "lie_identification.parquet"))
    col = palette()
    saturated = table.saturated_full_so.eq(True).fillna(False)
    baseline = table[(table.row_kind == "random_plane_baseline") & (~saturated)]
    fig = plt.figure(figsize=(6.15, 4.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.28, 0.92], hspace=0.55, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    for i, model in enumerate(MODELS):
        curve = baseline[baseline.model == model].groupby("ambient_dimension").excess_closure.max().sort_index()
        ax.plot(curve.index, curve.values, marker=MARK[model], ms=3.4, lw=1.0, color=col[i], label=SHORT[model])
        if 26 in curve.index:
            ax.scatter([26], [curve.loc[26]], s=35, marker=MARK[model], color=col[i], edgecolor="white", linewidth=0.4, zorder=4)
    ceiling = float(baseline.excess_closure.max())
    ax.axhline(ceiling, color="0.45", lw=0.7, ls="--")
    ax.axvspan(25.2, 26.8, color="0.5", alpha=0.10, lw=0)
    ax.text(0.03, 0.96, f"global maximum {ceiling:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=6.6)
    ax.set_xticks([8, 12, 16, 20, 26, 32, 40, 52])
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylim(-0.002, 0.061)
    ax.set_xlabel("ambient dimension")
    ax.set_ylabel("maximum excess closure")
    ax.set_title("(a) no closure concentration at 26", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", handlelength=1.4)

    ax = fig.add_subplot(gs[0, 1])
    fits = table[(table.row_kind == "candidate_fit") & (table.ambient_dimension == 26)]
    pretty = {
        "so(3)_plus_trivial_23": "so(3) + trivial 23",
        "so(4)_plus_trivial_22": "so(4) + trivial 22",
    }
    rng = np.random.default_rng(4)
    for y, model in enumerate(MODELS):
        g = fits[fits.model == model]
        ax.scatter(
            g.candidate_chordal_distance,
            y + rng.uniform(-0.12, 0.12, len(g)),
            s=13,
            color=col[y],
            alpha=0.55,
            edgecolor="none",
        )
        best = g.loc[g.candidate_chordal_distance.idxmin()]
        ax.scatter([best.candidate_chordal_distance], [y], s=52, marker="*", color="black", zorder=4)
        name = pretty.get(str(best.candidate), str(best.candidate).replace("_", " "))
        ax.text(
            float(best.candidate_chordal_distance) + 0.018,
            y + 0.20,
            f"best {name}: {best.candidate_chordal_distance:.2f}",
            fontsize=6.0,
            va="center",
        )
    ax.set_yticks(range(3))
    ax.set_yticklabels([SHORT[m] for m in MODELS])
    ax.set_ylim(-0.43, 2.52)
    ax.set_xlim(0.78, 1.67)
    ax.set_xlabel("normalized chordal distance")
    ax.set_title("(b) no candidate is close", fontsize=8.2)
    ax.grid(axis="x", alpha=0.45)
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1, :])
    controls = table[table.row_kind == "exact_control"].drop_duplicates("control")
    requested = [
        ("synthetic_compact_F4_on_26", "compact F4"),
        ("so(8)+su(5) dimension-52 impostor", "dimension-52 impostor"),
        ("synthetic_compact_F4_on_26_corrupted_1e-3", "F4 + 1e-3 corruption"),
        ("random_10_plane_in_so16", "random 10-plane"),
    ]
    values, labels = [], []
    for key, label in requested:
        row = controls[controls.control == key]
        if len(row):
            values.append(float(row.closure_defect.iloc[0]))
            labels.append(label)
    y = np.arange(len(values))
    ax.scatter(values, y, s=30, color=[col[2], col[2], col[1], col[3]], zorder=3)
    for x, yy in zip(values, y):
        shown = "0 exactly" if x == 0.0 else f"{x:.1e}"
        ax.annotate(shown, (x, yy), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.4)
    ax.set_xscale("symlog", linthresh=1.0e-12, linscale=0.55)
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 1.0e-12, 1.0e-6, 1.0])
    ax.set_xticklabels(["0", "1e-12", "1e-6", "1"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("closure defect (symmetric-log scale near zero)")
    ax.set_title("(c) the instrument closes exact controls and detects corruption", fontsize=8.2)
    ax.grid(axis="x", alpha=0.45)
    ax.grid(axis="y", visible=False)

    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.11, top=0.96)
    return finish(fig, os.path.join(out, "fig_closure.pdf"), es_save)


# ---------------------------------------------------------------------------
# FIG. 6  Thomas--Wigner law by exact support regime
# ---------------------------------------------------------------------------
def fig_tw_regimes(repo, out, es_save):
    import matplotlib.pyplot as plt

    table = pd.read_parquet(os.path.join(repo, "thomas_wigner.parquet"))
    # Both ordinates come from phi_model, so the rows without a compact angle are left out.
    table = table[has_compact_angle(table.phi_model)].copy()
    col = palette()
    table["regime"] = np.where(
        table.intersection_support_dimension == 0,
        "R3",
        np.where(table.intersection_support_dimension == table.union_support_dimension, "R1", "R2"),
    )
    order = ["R3", "R2", "R1"]
    x_for = {regime: i for i, regime in enumerate(order)}
    rcol = {"R3": col[1], "R2": col[0], "R1": col[2]}
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 3.02))

    ax = axes[0]
    rng = np.random.default_rng(3)
    for regime in order:
        g = table[table.regime == regime]
        xs = x_for[regime] + rng.uniform(-0.12, 0.12, len(g))
        ax.scatter(xs, g.envelope_occupancy, s=8, color=rcol[regime], alpha=0.38, edgecolor="none")
    communities = table[table.arm == "aggregate_community_pool"]
    offsets = {
        "EleutherAI/pythia-70m": (8, -15),
        "EleutherAI/pythia-160m": (8, 5),
        "gpt2": (-8, 6),
    }
    for row in communities.itertuples():
        x = x_for[row.regime]
        y = float(row.envelope_occupancy)
        ax.scatter([x], [y], s=72, marker="*", color="black", zorder=5)
        dx, dy = offsets[row.model]
        ax.annotate(
            f"{SHORT[row.model]} {y:.2f}",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            fontsize=6.4,
            arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "0.5"},
        )
    ax.axhline(1.0, color="0.35", lw=0.75, ls="--")
    ax.text(0.5, 1.06, "rank-two envelope", fontsize=6.0, ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks(range(3))
    ax.set_xticklabels(["R3\nnone", "R2\npartial", "R1\nexact"])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlim(-0.38, 2.38)
    ax.set_ylim(0.02, 300)
    ax.set_ylabel("envelope occupancy")
    ax.set_title("(a) support regimes are categorical", fontsize=8.2)

    ax = axes[1]
    single = table[table.arm == "single_edge"]
    aggregate = table[table.arm.str.startswith("aggregate")]
    ax.scatter(
        np.abs(single.phi_predicted),
        np.abs(single.phi_model),
        s=7,
        alpha=0.24,
        color=col[4],
        edgecolor="none",
        label="single edges",
    )
    ax.scatter(
        np.abs(aggregate.phi_predicted),
        np.abs(aggregate.phi_model),
        s=10,
        alpha=0.46,
        color=col[0],
        edgecolor="none",
        label="aggregate pools",
    )
    for row in communities.itertuples():
        x, y = abs(float(row.phi_predicted)), abs(float(row.phi_model))
        ax.scatter([x], [y], s=72, marker="*", color="black", zorder=5)
        offset = {"EleutherAI/pythia-70m": (7, -5), "gpt2": (8, -2)}.get(row.model, (5, 4))  # clear of the lines
        ax.annotate(SHORT[row.model], (x, y), xytext=offset, textcoords="offset points", fontsize=6.2)
    xmax = 0.49
    ax.plot([0, xmax], [0, xmax], color="0.45", lw=0.75, ls="--")
    ax.axhline(math.pi / 2, color="0.35", lw=0.7, ls=":")
    ax.text(xmax - 0.01, math.pi / 2 + 0.06, "quarter turn", fontsize=6.4, ha="right")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, math.pi + 0.08)
    ax.set_xlabel("predicted compact angle (rad)")
    ax.set_ylabel("observed model angle (rad)")
    ax.set_title("(b) scale proximity is not angle agreement", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", handletextpad=0.3)

    fig.tight_layout(pad=0.55, w_pad=1.1)
    return finish(fig, os.path.join(out, "fig_tw_regimes.pdf"), es_save)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--kit-python", default=None)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    es_save = setup_style(args.kit_python)
    for fn in (fig_typing, fig_dissociation, fig_triangles, fig_closure, fig_tw_regimes):
        print("wrote", fn(args.repo, args.out, es_save))


if __name__ == "__main__":
    main()
