"""Run the end-to-end FRP shear study reproduction."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .benchmarks import design_predictions, score_design
from .data import A_FILE, B_FILE, ROW_INFO, agreement, distributions, prepare_data
from .hierarchical import PARAMETERS, calibration, run_hierarchical
from .validation import run_validation, score_predictions, shap_rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wang", type=Path, default=A_FILE, help="Wang's original workbook containing the raw sheet")
    parser.add_argument("--zhao", type=Path, default=B_FILE, help="Zhao's original Table S1 workbook")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent outer validation fits")
    parser.add_argument("--draws", type=int, default=4000, help="Retained draws per chain")
    parser.add_argument("--burn", type=int, default=1500, help="Burn-in sweeps per chain")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one validation worker")
    if args.draws < 20 or args.burn < 0:
        parser.error("Use at least 20 retained draws and a nonnegative burn-in")
    with threadpool_limits(limits=1):
        run(args)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw, frame, a, b = prepare_data(args.wang, args.zhao)
    raw.to_csv(out / "specimen_provenance.csv", index=False)
    frame.to_csv(out / "harmonised_data.csv", index=False)
    audit = raw.groupby("database").agg(
        input_rows=("record_id", "size"),
        unique_source_references=("source_reference", "nunique"),
        continuous_sheets=("continuous", "sum"),
        missing_target=("vf", lambda v: v.isna().sum()),
        missing_fyv=("missing_fyv_in_source", "sum"),
        exact_numeric_duplicates=("exclusion", lambda status: status.eq("exact numeric duplicate").sum()),
        width_spacing_over_one=("ratio_gt_one", "sum"),
        tabulated_width_spacing_over_one=("ratio_as_tabulated_gt_one", "sum"),
        retained=("exclusion", lambda status: status.eq("").sum()),
    ).reset_index()
    audit.to_csv(out / "data_audit.csv", index=False)
    ks = distributions(frame)
    ks.to_csv(out / "distribution_shift.csv", index=False)
    stats, target = agreement(a, b)
    stats.to_csv(out / "transcription_agreement.csv", index=False)
    target.to_csv(out / "target_agreement.csv", index=False)
    pd.crosstab(a.config_code, b.config).to_csv(out / "configuration_agreement.csv")
    pair_columns = ["record_id", "source_specimen", "vf"]
    paired = a[["record_id", "programme", "source_specimen", "vf"]].rename(
        columns={column: f"{column}_A" for column in pair_columns},
    ).join(b[pair_columns].add_suffix("_B"))
    paired.to_csv(out / "paired_specimens.csv")
    raw.loc[raw.shared_candidate, ROW_INFO + ["exclusion"]].to_csv(out / "transfer_exclusions.csv", index=False)

    (predictions, splits, pooled_shap), tuning = run_validation(frame, a, b, args.jobs)
    predictions.to_csv(out / "point_predictions.csv", index=False)
    splits.to_csv(out / "split_assignments.csv", index=False)
    tuning.to_csv(out / "grid_search.csv", index=False)
    scores = score_predictions(predictions, ["regime", "subset", "model"])
    scores.to_csv(out / "point_metrics.csv", index=False)
    transfer_scores = score_predictions(
        predictions.loc[predictions.regime.eq("V3")],
        ["subset", "model", "outside_training_range"],
    )
    transfer_scores.to_csv(out / "transfer_range_metrics.csv", index=False)
    pooled_shap.to_csv(out / "pooled_oof_shap.csv", index=False)
    ranks, stability = shap_rankings(frame, pooled_shap)
    ranks.to_csv(out / "shap_rankings.csv", index=False)
    design = design_predictions(frame)
    design.to_csv(out / "design_predictions.csv", index=False)
    score_design(predictions, design).to_csv(out / "design_metrics.csv", index=False)

    uncertainty, diagnostics, variance, full, companion = run_hierarchical(frame, args.draws, args.burn)
    uncertainty.to_csv(out / "predictive_intervals.csv", index=False)
    diagnostics.to_csv(out / "mcmc_diagnostics.csv", index=False)
    variance.to_csv(out / "variance_decomposition.csv", index=False)
    np.savez_compressed(out / "posterior_draws.npz", parameters=PARAMETERS, eiv=full, companion=companion)
    coverage, uncertainty_summary = calibration(uncertainty)
    coverage.to_csv(out / "interval_calibration.csv", index=False)

    shared = raw.loc[raw.shared_candidate]
    summary = {
        "pooled_n": len(frame), "pooled_programmes": frame.programme.nunique(),
        "shared_candidate_keys": shared.specimen_key.nunique(),
        "shared_candidate_programmes": shared.programme.nunique(),
        "unambiguous_raw_pairs": len(a), "unambiguous_target_pairs": int((a.vf.notna() & b.vf.notna()).sum()),
        "hierarchical_grouped_metrics": uncertainty_summary, "shap_rank_stability": stability,
        "mcmc_chains": 4, "draws_per_chain": args.draws, "burn_in_per_chain": args.burn,
        "validation_workers": args.jobs, "python": platform.python_version(),
        "package_versions": {name: version(name) for name in [
            "arviz", "joblib", "matplotlib", "numpy", "openpyxl", "pandas", "scikit-learn", "scipy", "xgboost",
        ]},
        "input_sha256": {
            **{path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [args.wang, args.zhao]},
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    from .figures import make_figures

    make_figures(out, frame, ks, paired, scores, uncertainty, coverage, variance, diagnostics, full, ranks)
    print(f"Completed. Results are in {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
