"""Static figures for the reproduction report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .hierarchical import PARAMETERS
from .validation import LEARNERS

BLUE = "#245983"
ORANGE = "#ac591e"
GREY = "#64748b"
UNITS = {
    "bw": "Web width (mm)", "d": "Effective depth (mm)", "ad": "Shear span / depth",
    "fc": "Concrete strength (MPa)", "Ef": "FRP modulus (GPa)", "rhof": "FRP ratio (%)",
    "tf": "FRP thickness (mm)", "vf": "FRP contribution (kN)", "ratio": "Strip width / spacing",
    "ffu": "FRP tensile strength", "fyv": "Stirrup yield strength", "rhosv": "Transverse steel ratio",
    "alpha": "Fibre angle", "continuous": "Continuous sheet",
    "cfg_FW": "Full wrap", "cfg_SB": "Side bonding", "cfg_U": "U-jacket",
}


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def distribution_figure(directory, frame, ks):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), layout="constrained", sharey=True)
    for ax, row in zip(axes.flat, ks.itertuples(index=False)):
        for db, color in [("A", BLUE), ("B", ORANGE)]:
            x = np.sort(frame.loc[frame.database.eq(db), row.quantity])
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=f"DB-{db}", color=color)
        ax.set(xlabel=UNITS[row.quantity], title=f"D = {row.ks_d:.3f}   p = {row.p_value:.2g}")
    axes[0, 0].legend(loc="lower right")
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical cumulative proportion")
    fig.suptitle("Distributions in the two compilations")
    save(fig, directory, "01-distribution-shift.png")


def match_figure(directory, frame, paired):
    pair = paired.dropna().copy()
    geometry = frame.set_index("record_id")[["bw", "d"]]
    agreement = np.isclose(geometry.reindex(pair.record_id_A), geometry.reindex(pair.record_id_B)).all(axis=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.3), layout="constrained")
    for mask, color, name in [(agreement, BLUE, "Equal web width and depth"), (~agreement, ORANGE, "Different width or depth")]:
        ax.scatter(pair.loc[mask, "vf_A"], pair.loc[mask, "vf_B"], s=25, alpha=.75, color=color, label=name)
    limits = [0, 1.03 * pair[["vf_A", "vf_B"]].max().max()]
    ax.plot(limits, limits, color=GREY, linestyle="--", linewidth=1)
    ax.set(xlabel="DB-A contribution (kN)", ylabel="DB-B contribution (kN)",
           title="Agreement on matched physical specimens", xlim=limits, ylim=limits, aspect="equal")
    ax.legend(loc="upper left")
    save(fig, directory, "02-transcription-agreement.png")


def validation_figure(directory, scores, uncertainty):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
    score_table = scores.pivot(index=["regime", "subset"], columns="model", values="r2_kn").reindex(columns=LEARNERS)
    ax = axes[0]
    graphic = ax.imshow(score_table.clip(-.6, 1), cmap="RdYlBu", vmin=-.6, vmax=1, aspect="auto")
    ax.set_xticks(range(len(LEARNERS)), LEARNERS, rotation=25, ha="right")
    ax.set_yticks(range(len(score_table)), [f"{v} · {s}" for v, s in score_table.index])
    for (i, j), value in np.ndenumerate(score_table.to_numpy()):
        label = f"{value:.1e}" if abs(value) >= 1000 else f"{value:.3f}"
        ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white" if value < -.5 else "black")
    ax.set_title("All six learners")
    fig.colorbar(graphic, ax=ax, shrink=.75, label="R² (colour floor −0.6)")
    ax = axes[1]
    order = ["V1", "V2", "V3", "V4", "V5"]
    best = scores.loc[scores.model.isin(["RF", "XGBoost", "XGB-mono"])].groupby("regime").r2_kn.max()
    y = uncertainty.vf.to_numpy()
    tree = best.reindex(order)
    ax.bar(order, tree, color=BLUE, label="Best tree ensemble")
    result = 1 - np.square(y - uncertainty.prediction_kn).sum() / np.square(y - y.mean()).sum()
    ax.scatter(["V4"], [result], color=ORANGE, label="HB-EIV grouped", zorder=4)
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set(ylabel="R² (kN scale)", title="Best score in each regime")
    ax.legend()
    save(fig, directory, "03-validation-regimes.png")


def transfer_figure(directory, scores):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for ax, subset in zip(axes, ["A->B", "B->A"]):
        part = scores.loc[scores.subset.eq(subset)]
        for outside, offset, color in [(False, -.18, BLUE), (True, .18, ORANGE)]:
            rows = part.loc[part.outside_training_range.eq(outside)].set_index("model").reindex(LEARNERS)
            name = "Outside" if outside else "Inside"
            values = rows.r2_kn.to_numpy()
            ax.bar(np.arange(len(LEARNERS)) + offset, np.maximum(values, -1.5), width=.35,
                   color=color, label=f"{name} (n={rows.n.iloc[0]})")
            for x, value in enumerate(values):
                if value < -1.5:
                    label = f"{value:.1e}" if abs(value) >= 1000 else f"{value:.1f}"
                    ax.text(x + offset, -1.46, label, color="white", size=7,
                            ha="center", va="bottom", rotation=90)
        ax.set_xticks(range(len(LEARNERS)), LEARNERS, rotation=25, ha="right")
        ax.axhline(0, color=GREY, linewidth=1)
        ax.set_title(subset.replace("->", " → "))
        ax.legend(loc="upper right")
    axes[0].set_ylabel("R² (kN scale)")
    fig.suptitle("Cross-database transfer inside and outside the training ranges\nBars stop at R² = −1.5")
    save(fig, directory, "04-transfer-ranges.png")


def uncertainty_figure(directory, frame, coverage):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    ax = axes[0]
    nominal, observed = coverage[["nominal_coverage_pct", "coverage_pct"]].to_numpy().T
    ax.plot([48, 100], [48, 100], "--", color=GREY, linewidth=1)
    ax.plot(nominal, observed, marker="o", color=BLUE)
    ax.set(xlabel="Nominal coverage (%)", ylabel="Observed coverage (%)", title="Coverage on unseen programmes")
    ax = axes[1]
    ax.hist(frame.q95_kn / frame.q5_kn, bins=24, color=BLUE)
    ax.set(xlabel="Upper / lower 90% bound", ylabel="Specimens", title="Interval width")
    ax = axes[2]
    for row in frame.itertuples(index=False):
        ax.plot([row.vf, row.vf], [row.q5_kn, row.q95_kn], color=BLUE, alpha=.07, linewidth=.8)
    ax.scatter(frame.vf, frame.prediction_kn, s=8, alpha=.4, color=BLUE)
    extent = [.3, 1.1 * max(frame.vf.max(), frame.q95_kn.max())]
    ax.plot(extent, extent, "--", color=GREY, linewidth=1)
    ax.set(xlabel="Measured contribution (kN)", ylabel="Predicted contribution (kN)",
           xscale="log", yscale="log", xlim=extent, ylim=extent, title="Mean and 90% predictive interval")
    save(fig, directory, "05-predictive-calibration.png")


def posterior_figure(directory, variance, diagnostics, full):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    coef = diagnostics.loc[diagnostics.fit.eq("full EIV") & ~diagnostics.parameter.isin(["b0", "tau", "sigma"])]
    ax = axes[0]
    ax.errorbar(coef["mean"], np.arange(len(coef)),
                xerr=[coef["mean"] - coef.q025, coef.q975 - coef["mean"]], fmt="o", color=BLUE)
    ax.set_yticks(np.arange(len(coef)), coef.parameter)
    ax.axvline(0, color=GREY, linestyle="--", linewidth=1)
    ax.set(xlabel="Posterior coefficient (95% credible interval)", title="Standardised coefficients")
    ax.invert_yaxis()
    ax = axes[1]
    ax.barh(variance.model, variance.icc_mean, color=BLUE)
    ax.errorbar(variance.icc_mean, variance.model,
                xerr=[variance.icc_mean - variance.icc_q025, variance.icc_q975 - variance.icc_mean],
                fmt="none", color="#172236", capsize=3)
    ax.set(xlim=(0, 1), xlabel="Intraclass correlation", title="Residual variance associated with programme")
    save(fig, directory, "06-variance-decomposition.png")

    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained")
    for (trace, rank), param in zip(axes, ["b0", "tau", "sigma"]):
        series = full[:, :, PARAMETERS.index(param)]
        ranks = rankdata(series.ravel()).reshape(series.shape)
        for i, (draw, ranking) in enumerate(zip(series, ranks), 1):
            trace.plot(draw, linewidth=.45, alpha=.7, label=f"Chain {i}")
            rank.hist(ranking, bins=20, histtype="step")
        rank.axhline(series.shape[1] / 20, linestyle="--", color=GREY, linewidth=1)
        trace.set_ylabel(param)
        rank.set_ylabel("Count")
    axes[0, 0].legend(ncol=2)
    axes[-1, 0].set_xlabel("Retained draw")
    axes[-1, 1].set_xlabel("Pooled rank")
    fig.suptitle("Gibbs sampler diagnostics for the full HB-EIV fit")
    save(fig, directory, "07-sampler-diagnostics.png")


def design_figure(directory, scores):
    design = pd.read_csv(directory.parent / "design_metrics.csv")
    idx = ["regime", "subset"]
    comparison = design.pivot(index=idx, columns="model", values="r2_kn")
    comparison["Best fitted learner"] = scores.groupby(idx).r2_kn.max()
    fig, ax = plt.subplots(figsize=(10, 5.1), layout="constrained")
    labels = ["Best fitted learner", "ACI_440_2R_17", "fib_Bulletin_14"]
    for j, (method, label, color) in enumerate(zip(labels, ["Best fitted learner", "ACI 440.2R-17", "fib Bulletin 14"],
                                                  [BLUE, ORANGE, GREY])):
        ax.bar(np.arange(len(comparison)) + (j - 1) * .25, comparison[method], width=.24, label=label, color=color)
    ax.set_xticks(range(len(comparison)), [f"{v} · {s}" for v, s in comparison.index], rotation=25, ha="right")
    ax.set(ylabel="R² (kN scale)", title="Fitted learners and unfitted design benchmarks on the same specimens")
    ax.axhline(0, color="#172236", linewidth=.8)
    ax.legend()
    save(fig, directory, "08-design-comparison.png")


def shap_figure(directory, ranks):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    display = ranks.sort_values("pooled_oof_mean_abs_shap")
    axes[0].barh(display.feature.map(UNITS), display.pooled_oof_mean_abs_shap, color=BLUE)
    axes[0].set(xlabel="Mean absolute SHAP value (log kN)", title="Pooled out-of-fold importance")
    ax = axes[1]
    ax.scatter(ranks.A_rank, ranks.B_rank, color=ORANGE)
    limits = [.5, len(ranks) + .5]
    ax.plot(limits, limits, "--", color=GREY, linewidth=1)
    for point in ranks.loc[ranks.rank_shift_B_vs_A.abs().ge(4)].itertuples():
        ax.annotate(point.feature, (point.A_rank, point.B_rank), xytext=(4, 3), textcoords="offset points")
    ax.set(xlabel="DB-A rank", ylabel="DB-B rank", title="Rank agreement across compilations",
           xlim=limits, ylim=limits, aspect="equal")
    save(fig, directory, "09-shap-importance.png")


def make_figures(out, frame, ks, paired, scores, uncertainty, coverage, variance, diagnostics, full, ranks):
    directory = Path(out) / "figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    distribution_figure(directory, frame, ks)
    match_figure(directory, frame, paired)
    validation_figure(directory, scores, uncertainty)
    transfer_figure(directory, pd.read_csv(out / "transfer_range_metrics.csv"))
    uncertainty_figure(directory, uncertainty, coverage)
    posterior_figure(directory, variance, diagnostics, full)
    design_figure(directory, scores)
    shap_figure(directory, ranks)
