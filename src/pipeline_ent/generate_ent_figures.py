#!/usr/bin/env python3
"""Generate E-NT manuscript figures from locked artifacts.

Outputs under science/epigenetic_buffer/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "science" / "epigenetic_buffer" / "phase1"
PHASE3 = ROOT / "science" / "epigenetic_buffer" / "phase3"
OUT = ROOT / "science" / "epigenetic_buffer" / "figures"

# Journal-friendly defaults
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _box(ax, xy, w, h, text, fc, ec="#333333", fontsize=8.0):
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.0,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.1,
            color="#444444",
        )
    )


def fig1a():
    """Schematic: unconditioned DMR vs E-NT residual selection (panels A/B)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.05)
        ax.axis("off")

    ax = axes[0]
    ax.text(0.02, 1.02, "A", fontsize=13, fontweight="bold", va="top")
    ax.set_title("Unconditioned DMR selection", fontsize=11, pad=10)
    ax.text(0.50, 0.96, "Confounds retained", ha="center", fontsize=8, color="#a63603", style="italic")
    _box(ax, (0.16, 0.78), 0.68, 0.12, "Tumor methylation (all probes)", "#deebf7")
    _arrow(ax, (0.50, 0.78), (0.50, 0.70))
    _box(ax, (0.16, 0.54), 0.68, 0.14, "Tumor vs normal\n(or cross-type contrast)", "#fee6ce")
    _arrow(ax, (0.50, 0.54), (0.50, 0.46))
    _box(ax, (0.16, 0.30), 0.68, 0.12, "Significant DMRs", "#fdd0a2")
    _arrow(ax, (0.50, 0.30), (0.50, 0.22))
    _box(
        ax,
        (0.10, 0.04),
        0.80,
        0.14,
        "Lineage / purity buffer mixed\nwith possible functional hits",
        "#fcae91",
        fontsize=7.5,
    )

    ax = axes[1]
    ax.text(0.02, 1.02, "B", fontsize=13, fontweight="bold", va="top")
    ax.set_title("E-NT residual selection", fontsize=11, pad=10)
    ax.text(
        0.50,
        0.96,
        "Field effects removed first",
        ha="center",
        fontsize=8,
        color="#006d2c",
        style="italic",
    )
    _box(ax, (0.16, 0.78), 0.68, 0.12, r"$\beta = L + M + T + \varepsilon$", "#deebf7")
    _arrow(ax, (0.50, 0.78), (0.50, 0.70))
    _box(
        ax,
        (0.08, 0.50),
        0.84,
        0.16,
        "Condition on lineage ($L$),\nsomatic load ($M$), purity ($T$)",
        "#c7e9c0",
        fontsize=8,
    )
    _arrow(ax, (0.50, 0.50), (0.50, 0.42))
    _box(ax, (0.16, 0.26), 0.68, 0.12, r"High-$\varepsilon$ residual candidates", "#fff7bc")
    _arrow(ax, (0.50, 0.26), (0.50, 0.18))
    _box(ax, (0.10, 0.02), 0.80, 0.12, "DepMap CRISPR dependency contrast", "#a1dab4", fontsize=8)

    fig.suptitle("Figure 1 — Epigenetic Neutrality Test schematic", fontsize=12, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def fig1b():
    specs = [
        ("Mutation", PHASE1 / "ent_residual_mut"),
        ("Mutation+CNV", PHASE1 / "ent_residual_mutcnv"),
        ("Mutation+purity", PHASE1 / "ent_residual_mut_purity"),
    ]
    col_map = {
        "Lineage": "frac_lineage",
        "Somatic": "frac_somatic",
        "Purity": "frac_purity",
        "Residual": "frac_residual",
    }
    colors = {
        "Lineage": "#2c7fb8",
        "Somatic": "#41b6c4",
        "Purity": "#7fcdbb",
        "Residual": "#fdae6b",
    }
    cols = list(col_map)

    means = []
    sds = []
    labels = []
    for label, ddir in specs:
        summary = ddir / "ent_residual_summary.json"
        probes = ddir / "probe_ent_results.csv"
        if not summary.exists():
            continue
        d = json.loads(summary.read_text())["variance_decomposition_mean"]
        row_m = {
            "Lineage": float(d["mean_frac_lineage"]) * 100,
            "Somatic": float(d["mean_frac_somatic"]) * 100,
            "Purity": float(d.get("mean_frac_purity", 0.0) or 0.0) * 100,
            "Residual": float(d["mean_frac_residual"]) * 100,
        }
        row_s = {c: 0.0 for c in cols}
        if probes.exists():
            pdf = pd.read_csv(probes)
            for c, col in col_map.items():
                if col in pdf.columns:
                    row_s[c] = float(pdf[col].std(ddof=1)) * 100
        means.append(row_m)
        sds.append(row_s)
        labels.append(label)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(labels))
    width = 0.18
    offsets = np.linspace(-(len(cols) - 1) / 2, (len(cols) - 1) / 2, len(cols)) * width

    for j, col in enumerate(cols):
        vals = np.array([m[col] for m in means])
        errs = np.array([s[col] for s in sds])
        # Suppress near-zero purity stacks that are definitionally absent
        plot_vals = np.where(vals < 1e-6, 0.0, vals)
        plot_errs = np.where(plot_vals < 1e-6, 0.0, errs)
        ax.bar(
            x + offsets[j],
            plot_vals,
            width=width * 0.92,
            color=colors[col],
            edgecolor="none",
            label=col,
            zorder=2,
        )
        ax.errorbar(
            x + offsets[j],
            plot_vals,
            yerr=plot_errs,
            fmt="none",
            ecolor="#333333",
            elinewidth=0.8,
            capsize=2.2,
            capthick=0.8,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Probe variance share (%, mean ± SD)")
    ax.set_ylim(0, 105)
    ax.set_title("Figure 1C — Probe-level variance decomposition")
    handles = [
        Patch(facecolor=colors[c], edgecolor="#333333", linewidth=0.4, label=c) for c in cols
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.98),
        handlelength=1.2,
        handleheight=0.9,
        fontsize=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def fig2():
    """Nested-CV integrity: observed outer BA vs shuffled-label controls."""
    # Consistent order: 8-type then 33-type; balanced then all-matched within each
    specs = [
        ("8-type\nbalanced", PHASE1 / "lineage_meth_balanced" / "nested_cv_summary.json"),
        ("8-type\nall-matched", PHASE1 / "lineage_meth_all_matched" / "nested_cv_summary.json"),
        ("33-type\nbalanced", PHASE1 / "pancan33_meth_balanced" / "nested_cv_summary.json"),
        ("33-type\nall-matched", PHASE1 / "pancan33_meth_all_matched" / "nested_cv_summary.json"),
    ]
    labels, obs_means, obs_stds, shuf_means, chances = [], [], [], [], []
    for lab, path in specs:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        labels.append(lab)
        obs_means.append(d["outer_ba_mean"] * 100)
        obs_stds.append(d["outer_ba_std"] * 100)
        sh = d.get("shuffled_label_control") or {}
        shuf_means.append((sh.get("outer_ba_mean") or 0) * 100)
        chances.append((sh.get("expected_chance") or (1.0 / d.get("n_classes", 8))) * 100)

    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax = axes[0]
    ax.text(-0.12, 1.05, "A", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
    ax.bar(
        x - width / 2,
        obs_means,
        width,
        yerr=obs_stds,
        capsize=3,
        color="#2c7fb8",
        label="Observed nested BA",
        error_kw={"elinewidth": 0.9},
    )
    ax.bar(x + width / 2, shuf_means, width, color="#fdd0a2", label="Shuffled-label nested BA")
    for i, c in enumerate(chances):
        ax.hlines(c, i - 0.42, i + 0.42, colors="#e6550d", linestyles="--", lw=1.1)
    # single chance legend entry
    ax.plot([], [], color="#e6550d", ls="--", lw=1.1, label="Chance (1 / n classes)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Lineage prediction integrity")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.98))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.text(-0.12, 1.05, "B", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
    pancan = PHASE1 / "pancan33_meth_all_matched" / "nested_cv_summary.json"
    if pancan.exists():
        d = json.loads(pancan.read_text())
        scores = np.array(d["outer_ba_scores"]) * 100
        sh = d.get("shuffled_label_control") or {}
        shuf = np.array(sh.get("outer_ba_scores") or [sh.get("outer_ba_mean", 0)]) * 100
        chance = (sh.get("expected_chance") or 1 / 33) * 100
        rng = np.random.RandomState(0)
        ax.scatter(
            rng.normal(1, 0.035, size=len(scores)),
            scores,
            s=40,
            color="#2c7fb8",
            alpha=0.9,
            zorder=3,
            label="Observed folds",
        )
        ax.scatter(
            rng.normal(2, 0.035, size=len(shuf)),
            shuf,
            s=40,
            color="#fdae6b",
            alpha=0.9,
            zorder=3,
            label="Shuffled folds",
        )
        ax.axhline(chance, color="#e6550d", ls="--", lw=1.1, label=f"Chance ({chance:.1f}%)")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Observed", "Shuffled"])
        ax.set_xlim(0.5, 2.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Balanced accuracy (%)")
        ax.set_title("PanCan33 outer-fold scores (33 types)")
        ax.legend(frameon=False, fontsize=7.5, loc="center right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Figure 2 — Nested cross-validation integrity", fontsize=12, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def fig3():
    cand = pd.read_csv(PHASE3 / "residual_candidate_depmap_scores.csv", index_col=0).squeeze("columns")
    ctrl = pd.read_csv(PHASE3 / "lineage_control_depmap_scores.csv", index_col=0).squeeze("columns")
    series = [("E-NT residual\ncandidates", cand), ("Lineage\ncontrols", ctrl)]
    for path, lab in [
        (PHASE3 / "dmr_proxy_control_depmap_scores.csv", "DMR-proxy\ncontrols"),
        (PHASE3 / "tn_dmr_control_depmap_scores.csv", "Raw TN-DMR\ncontrols"),
        (PHASE3 / "conditioned_remain_control_depmap_scores.csv", "Conditioned\nremaining DMRs"),
    ]:
        if path.exists():
            series.append((lab, pd.read_csv(path, index_col=0).squeeze("columns")))

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    data = [s.dropna().to_numpy(dtype=float) for _, s in series]
    labels = [lab for lab, _ in series]
    positions = np.arange(1, len(labels) + 1)

    parts = ax.violinplot(
        data,
        positions=positions,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        widths=0.85,
    )
    for body in parts["bodies"]:
        body.set_facecolor("#9ecae1")
        body.set_edgecolor("#6baed6")
        body.set_alpha(0.75)

    ax.boxplot(
        data,
        positions=positions,
        widths=0.16,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#e6550d", linewidth=1.4),
        boxprops=dict(facecolor="white", color="#333333", linewidth=0.9),
        whiskerprops=dict(color="#333333", linewidth=0.9),
        capprops=dict(color="#333333", linewidth=0.9),
    )

    # Light jitter of a subsample of points for tails (avoid double-median confusion)
    rng = np.random.RandomState(1)
    for i, vals in enumerate(data):
        if len(vals) > 400:
            vals = rng.choice(vals, size=400, replace=False)
        jitter = rng.normal(positions[i], 0.04, size=len(vals))
        ax.scatter(jitter, vals, s=3, color="#555555", alpha=0.12, zorder=1, linewidths=0)

    ax.axhline(0, color="#999999", lw=0.8, ls="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Chronos gene effect\n(more negative = more dependent)")
    ax.set_title("Figure 3 — DepMap CRISPR dependency contrast")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(ymin, -3.2), 0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        1,
        0.55,
        f"mean = {cand.mean():.2f}",
        ha="center",
        fontsize=7.5,
        color="#08519c",
    )
    ax.text(
        0.5,
        -0.22,
        "Lineage controls: lineage-dominated, non-residual probes.  "
        "DMR-proxy controls: top-decile lineage R², non-residual probes.  "
        "Raw TN-DMR / Conditioned remaining: tumor–normal DMR gene sets.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        color="#444444",
        wrap=True,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    return fig


def fig4():
    """Prevalence among raw cancer DMRs after type+purity conditioning."""
    path = PHASE1 / "tn_dmr_conditioned" / "tn_dmr_conditioned_summary.json"
    if not path.exists():
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "Conditioned DMR summary missing", ha="center")
        ax.axis("off")
        return fig
    s = json.loads(path.read_text())
    n_raw = int(s["n_raw_consensus_probes"])
    n_remain = int(s["n_remain_in_raw_universe"])
    n_buffer = n_raw - n_remain
    frac = 100 * float(s["frac_buffer_among_raw_dmrs"])

    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    bars = ax.bar(
        ["Buffer\n(call lost)", "Remaining\n(call retained)"],
        [n_buffer, n_remain],
        color=["#fdae6b", "#9ecae1"],
        edgecolor="#333333",
        width=0.62,
    )
    for bar, n, pct in zip(bars, [n_buffer, n_remain], [frac, 100 - frac]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 60,
            f"{n:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel(f"Probes in raw consensus set (n = {n_raw:,})")
    ax.set_ylim(0, max(n_buffer, n_remain) * 1.22)
    ax.set_title(
        "Figure 4 — Buffer among consensus cancer DMRs\n"
        f"after type + purity conditioning ({frac:.1f}% lose DMR status)"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, maker in [
        ("fig1a_ent_schematic", fig1a),
        ("fig1b_variance_decomposition", fig1b),
        ("fig2_nested_cv_integrity", fig2),
        ("fig3_depmap_dependency", fig3),
        ("fig4_dmr_buffer_prevalence", fig4),
    ]:
        fig = maker()
        fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("Wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
