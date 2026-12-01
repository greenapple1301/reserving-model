"""Figures for the reserving analysis. Every caption carries provenance."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK = "#101820"
TEAL = "#0B6E6E"
OCHRE = "#C9A227"
BAND = "#E3D6AE"
MUTED = "#5C6771"
GRID = "#DCDFD9"


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=9)


def _stamp(fig, prov: dict):
    fig.text(
        0.01,
        0.008,
        f"{prov['source']} | {prov['line_of_business']} | "
        f"{prov['n_carriers']} carriers | {prov['accident_years']} | {prov['measure']}",
        fontsize=7,
        color=MUTED,
        family="monospace",
    )


def plot_development(tri, prov, path):
    """Cumulative development by accident year, plus individual link ratios."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=160)

    df = tri.to_frame()
    cmap = plt.cm.viridis(np.linspace(0.05, 0.9, len(df)))
    for c, (o, row) in zip(cmap, df.iterrows()):
        axes[0].plot(df.columns, row.values, marker="o", ms=3.2, lw=1.3, color=c, label=str(o))
    axes[0].set_xlabel("Development age (months)", fontsize=10)
    axes[0].set_ylabel("Cumulative paid loss (USD 000s)", fontsize=10)
    axes[0].set_title("Paid development by accident year", fontsize=11, loc="left", color=INK)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)

    lr = tri.link_ratios()
    for j, col in enumerate(lr.columns):
        vals = lr[col].dropna()
        axes[1].scatter([j] * len(vals), vals, s=18, color=TEAL, alpha=0.6, edgecolor="none")
    from .core import development_factors

    f = development_factors(tri, average="volume")
    axes[1].plot(range(len(f)), f, color=INK, lw=1.8, marker="s", ms=4,
                 label="Volume-weighted LDF")
    axes[1].axhline(1.0, color=MUTED, ls=":", lw=0.9)
    axes[1].set_xticks(range(len(lr.columns)))
    axes[1].set_xticklabels(lr.columns, rotation=45, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Age-to-age factor", fontsize=10)
    axes[1].set_title("Link ratios and selected development factors",
                      fontsize=11, loc="left", color=INK)
    axes[1].legend(fontsize=8.5, frameon=False)
    axes[1].set_yscale("log")

    for ax in axes:
        _style(ax)
    _stamp(fig, prov)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_residuals(resid: pd.DataFrame, prov, path):
    """
    Residual diagnostics - the three testable Mack assumptions.

    Structure in any of these panels means the chain ladder is missing an
    effect the data contains.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=160)

    panels = [
        ("calendar", "Calendar year", "Trend here breaks assumption (M1)"),
        ("dev", "Development age", "Structure here means the factors are misspecified"),
        ("fitted", "Fitted value", "A fan shape breaks the variance assumption (M2)"),
    ]
    for ax, (col, xlab, sub) in zip(axes, panels):
        x = resid[col].to_numpy(dtype=float)
        y = resid["residual"].to_numpy(dtype=float)
        ax.scatter(x, y, s=20, color=TEAL, alpha=0.65, edgecolor="none")
        ax.axhline(0, color=OCHRE, lw=1.3)
        if col == "fitted":
            # continuous axis: bin into quantile groups before averaging,
            # otherwise the "trend" line just joins every point in order
            bins = pd.qcut(x, q=min(8, len(np.unique(x))), duplicates="drop")
            gm = pd.DataFrame({"x": x, "y": y, "b": bins}).groupby("b", observed=True).mean(numeric_only=True)
            ax.plot(gm["x"], gm["y"], color=INK, lw=1.4, marker="o", ms=4)
            ax.set_xscale("log")
        else:
            gm = resid.groupby(col)["residual"].mean()
            ax.plot(gm.index.astype(float), gm.values, color=INK, lw=1.4, marker="o", ms=3.5)
        ax.set_xlabel(xlab, fontsize=10)
        ax.set_ylabel("Standardised residual", fontsize=10)
        ax.set_title(sub, fontsize=9.5, loc="left", color=MUTED)
        _style(ax)

    fig.suptitle("Chain ladder residual diagnostics", fontsize=12, x=0.008, ha="left",
                 color=INK, y=0.99)
    _stamp(fig, prov)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_reserve_uncertainty(mack_res, bf_df, prov, path):
    """Reserve by accident year: chain ladder with Mack error bars, versus BF."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    x = np.arange(len(mack_res.origin))

    axes[0].bar(x - 0.19, mack_res.reserve, width=0.38, color=TEAL,
                label="Chain ladder")
    axes[0].errorbar(x - 0.19, mack_res.reserve, yerr=1.96 * mack_res.se_reserve,
                     fmt="none", ecolor=INK, elinewidth=1.1, capsize=3,
                     label="±1.96 × Mack SE")
    axes[0].bar(x + 0.19, bf_df["bf_reserve"].to_numpy(), width=0.38,
                color=OCHRE, alpha=0.85, label="Bornhuetter-Ferguson")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mack_res.origin, rotation=45, fontsize=8.5)
    axes[0].set_ylabel("Reserve (USD 000s)", fontsize=10)
    axes[0].set_title("Reserve by accident year, two methods", fontsize=11,
                      loc="left", color=INK)
    axes[0].legend(fontsize=8.5, frameon=False)

    proc = mack_res.process_se ** 2
    param = mack_res.parameter_se ** 2
    tot = proc + param
    with np.errstate(invalid="ignore", divide="ignore"):
        pp = np.where(tot > 0, proc / tot, np.nan)
    axes[1].bar(x, pp * 100, color=TEAL, label="Process variance")
    axes[1].bar(x, (1 - pp) * 100, bottom=pp * 100, color=BAND,
                label="Parameter variance")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mack_res.origin, rotation=45, fontsize=8.5)
    axes[1].set_ylabel("Share of variance (%)", fontsize=10)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Where the uncertainty comes from", fontsize=11,
                      loc="left", color=INK)
    axes[1].legend(fontsize=8.5, frameon=False, loc="lower right")

    for ax in axes:
        _style(ax)
    _stamp(fig, prov)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_bootstrap(boot, mack_res, prov, path):
    """Predictive reserve distribution with the percentiles a capital model uses."""
    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=160)

    r = boot.reserves
    ax.hist(r, bins=70, color=BAND, edgecolor="white", linewidth=0.4, density=True)

    for q, style in ((50, "-"), (75, "--"), (99.5, ":")):
        v = np.percentile(r, q)
        ax.axvline(v, color=INK if q == 50 else OCHRE, lw=1.5, ls=style)
        ax.text(v, ax.get_ylim()[1] * 0.96, f" {q}th\n {v:,.0f}", fontsize=8.5,
                color=INK if q == 50 else "#8a6d12", va="top")

    ax.axvline(mack_res.total_reserve, color=TEAL, lw=2.0)
    ax.text(mack_res.total_reserve, ax.get_ylim()[1] * 0.55,
            f" Chain ladder\n {mack_res.total_reserve:,.0f}",
            fontsize=8.5, color=TEAL, va="top")

    ax.set_xlabel("Total reserve (USD 000s)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(
        f"ODP bootstrap predictive distribution ({boot.n_sims:,} simulations)",
        fontsize=11, loc="left", color=INK,
    )
    _style(ax)
    _stamp(fig, prov)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_sensitivity(sens: pd.DataFrame, prov, path):
    """Reserve under alternative method assumptions - the range that matters."""
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=160)

    y = np.arange(len(sens))
    base = sens["reserve"].iloc[0]
    colors = [TEAL if i == 0 else "#9BB7B4" for i in range(len(sens))]
    ax.barh(y, sens["reserve"], color=colors, height=0.62)
    ax.axvline(base, color=INK, lw=1.3, ls="--")
    ax.text(base, -0.9, f"  baseline {base:,.0f}", fontsize=8.5, color=INK)

    for i, (v, lab) in enumerate(zip(sens["reserve"], sens["scenario"])):
        pct = (v / base - 1) * 100
        ax.text(v, i, f"  {v:,.0f}  ({pct:+.1f}%)", va="center", fontsize=8.5, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(sens["scenario"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Total reserve (USD 000s)", fontsize=10)
    ax.set_title("Sensitivity to method and assumption choices", fontsize=11,
                 loc="left", color=INK)
    ax.set_xlim(0, sens["reserve"].max() * 1.30)
    _style(ax)
    _stamp(fig, prov)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
