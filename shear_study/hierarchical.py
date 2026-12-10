"""Hierarchical errors-in-variables model from §6 and Appendix B."""

import arviz as az
import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular
from sklearn.preprocessing import StandardScaler

from .data import ROW_INFO
from .validation import grouped_splits, metrics

LOG_FEATURES = ["bw", "d", "ad", "fc", "Ef", "rhof"]
COEFFICIENTS = ["b0", *[f"log_{name}" for name in LOG_FEATURES], "rhosv", "cfg_FW", "cfg_SB", "alpha_45"]
PARAMETERS = COEFFICIENTS + ["tau", "sigma"]
PAPER_LOG_SD = np.array([.001, .016, .069, .093, .241, .059])
PAPER_TARGET_LOG_SD = .121
LATENT_PRIOR_PRECISION = 1 / 1.5**2
VAR_PRIOR_SHAPE = 2
VAR_PRIOR_SCALE = .5
LEVELS = np.array([.50, .60, .70, .80, .85, .90, .95, .98])
QUANTILES = np.unique(np.round(np.r_[(1 - LEVELS) / 2, .50, (1 + LEVELS) / 2], 6))


def feature_matrix(frame):
    remaining = frame[["rhosv", "cfg_FW", "cfg_SB"]].assign(alpha_45=frame.alpha.eq(45).astype(int))
    return np.column_stack([np.log(frame[LOG_FEATURES]), remaining])


def gibbs_chain(x, log_vf, groups, cov_sd, target_sd, rng, draws, burn):
    n, p = x.shape
    k = len(LOG_FEATURES)
    positions = slice(1, k + 1)
    design = np.column_stack([np.ones(n), x])
    counts = np.bincount(groups)
    group_count = len(counts)
    prior = np.diag([1 / 25, *np.ones(p)])
    coeff = rng.normal(0, .15, p + 1)
    coeff[0] = log_vf.mean() + rng.normal(0, .5)
    residual_var = rng.uniform(.2, 1.2)
    programme_var = rng.uniform(.1, .9)
    offsets = np.zeros(group_count)
    clean_response = log_vf.copy()
    target_var = target_sd**2
    if target_var:
        target_precision = 1 / target_var
    if cov_sd is not None:
        measurement_precision = 1 / cov_sd**2
        latent_prior = np.diag(measurement_precision + LATENT_PRIOR_PRECISION)
        observed_term = x[:, :k] * measurement_precision

    samples = np.empty((draws, len(PARAMETERS)))
    for step in range(burn + draws):
        if target_var:
            # Augment the unobserved error-free log response so sigma² stays conjugate.
            conditional_var = 1 / (1 / residual_var + target_precision)
            clean_response = conditional_var * (
                (design @ coeff + offsets[groups]) / residual_var + log_vf * target_precision
            ) + rng.normal(0, np.sqrt(conditional_var), n)

        precision = design.T @ design / residual_var + prior
        factor = np.linalg.cholesky(precision)
        rhs = design.T @ (clean_response - offsets[groups]) / residual_var
        coeff = cho_solve((factor, True), rhs)
        coeff += solve_triangular(factor, rng.standard_normal(p + 1), lower=True, trans="T")

        residuals = clean_response - design @ coeff
        sums = np.bincount(groups, weights=residuals, minlength=group_count)
        # Draw unit-scale random effects and rescale before the conjugate tau² update.
        # This is a Gaussian draw in non-centred coordinates with tau held fixed.
        tau = np.sqrt(programme_var)
        precision_unit = 1 + counts * programme_var / residual_var
        unit_effects = tau * sums / (residual_var * precision_unit)
        unit_effects += rng.standard_normal(group_count) / np.sqrt(precision_unit)
        offsets = tau * unit_effects

        if cov_sd is not None:
            beta = coeff[positions]
            precision = latent_prior + np.outer(beta, beta) / residual_var
            factor = np.linalg.cholesky(precision)
            residual = clean_response - offsets[groups] - coeff[0] - design[:, k + 1:] @ coeff[k + 1:]
            rhs = observed_term + residual[:, None] * beta / residual_var
            means = cho_solve((factor, True), rhs.T).T
            noise = solve_triangular(factor, rng.standard_normal((k, n)), lower=True, trans="T")
            design[:, positions] = means + noise.T

        residuals = clean_response - design @ coeff - offsets[groups]
        residual_var = (VAR_PRIOR_SCALE + residuals @ residuals / 2) / rng.gamma(VAR_PRIOR_SHAPE + n / 2)
        programme_var = (
            (VAR_PRIOR_SCALE + offsets @ offsets / 2) / rng.gamma(VAR_PRIOR_SHAPE + group_count / 2)
        )
        if step >= burn:
            samples[step - burn] = np.r_[coeff, np.sqrt(programme_var), np.sqrt(residual_var)]
    return samples


def fit_chains(train, seed, draws, burn, eiv=True):
    scaler = StandardScaler()
    x = scaler.fit_transform(feature_matrix(train))
    cov_sd = PAPER_LOG_SD / scaler.scale_[:len(LOG_FEATURES)] if eiv else None
    target_sd = PAPER_TARGET_LOG_SD if eiv else 0
    groups, _ = pd.factorize(train.programme, sort=True)
    y = np.log(train.vf.to_numpy())
    chains = np.stack([
        gibbs_chain(x, y, groups, cov_sd, target_sd, np.random.default_rng(chain), draws, burn)
        for chain in np.random.SeedSequence(seed).spawn(4)
    ])
    return chains, scaler, cov_sd, target_sd


def predict(chains, test, scaler, cov_sd, target_sd, seed):
    draws = chains.reshape(-1, chains.shape[-1])
    rng = np.random.default_rng(seed)
    k = len(LOG_FEATURES)
    x = scaler.transform(feature_matrix(test))
    measurement_precision = 1 / cov_sd**2
    posterior_var = 1 / (measurement_precision + LATENT_PRIOR_PRECISION)
    x[:, :k] *= posterior_var * measurement_precision

    coeff, tau, sigma = draws[:, :-2], draws[:, -2], draws[:, -1]
    mean_log = coeff[:, :1] + coeff[:, 1:] @ x.T
    latent_var = coeff[:, 1:k + 1]**2 @ posterior_var
    individual_var = sigma**2 + target_sd**2 + latent_var
    total_var = tau**2 + individual_var
    # Test specimens from the same unseen programme share its simulated offset.
    group_id, groups = pd.factorize(test.programme, sort=True)
    group_effects = rng.standard_normal((len(draws), len(groups))) * tau[:, None]
    y = mean_log + group_effects[:, group_id]
    y += rng.standard_normal(mean_log.shape) * np.sqrt(individual_var[:, None])
    quantile_kn = np.exp(np.quantile(y, QUANTILES, axis=0))
    out = test[ROW_INFO + ["vf"]].reset_index(drop=True).copy()
    out["prediction_kn"] = np.exp(mean_log + total_var[:, None] / 2).mean(axis=0)
    for q, value in zip(QUANTILES, quantile_kn):
        out[quantile_column(q)] = value
    return out


def quantile_column(q):
    return f"q{q * 100:g}_kn"


def diagnostics(chains, fit_name):
    results = []
    for i, param in enumerate(PARAMETERS):
        values = chains[:, :, i]
        results.append({
            "fit": fit_name, "parameter": param, "mean": values.mean(), "sd": values.std(ddof=1),
            "q025": np.quantile(values, .025), "q975": np.quantile(values, .975),
            "rank_rhat": float(az.rhat(values)), "ess_bulk": float(az.ess(values, method="bulk")),
            "ess_tail": float(az.ess(values, method="tail", prob=(.05, .95))), "mcse_mean": float(az.mcse(values)),
        })
    return pd.DataFrame(results)


def variance_summary(chains, model):
    programme_var = chains[:, :, -2]**2
    residual_var = chains[:, :, -1]**2
    icc = programme_var / (programme_var + residual_var)
    return {
        "model": model, "tau_log_sd": np.sqrt(programme_var).mean(),
        "sigma_log_sd": np.sqrt(residual_var).mean(),
        "icc_mean": icc.mean(), "icc_q025": np.quantile(icc, .025), "icc_q975": np.quantile(icc, .975),
    }


def calibration(predictions):
    rows = []
    for level in LEVELS:
        lower = predictions[quantile_column((1 - level) / 2)]
        upper = predictions[quantile_column((1 + level) / 2)]
        inside = predictions.vf.ge(lower) & predictions.vf.le(upper)
        rows.append({
            "nominal_coverage_pct": 100 * level, "coverage_pct": 100 * inside.mean(),
            "median_upper_lower_ratio": np.median(upper / lower),
        })
    summary = metrics(predictions.vf, predictions.prediction_kn)
    summary["below_characteristic_pct"] = 100 * predictions.vf.lt(predictions.q5_kn).mean()
    return pd.DataFrame(rows), summary


def run_hierarchical(frame, draws, burn):
    predictions = []
    diagnostic_tables = []
    print(f"HB-EIV full fit, 4 × {draws} draws after {burn} burn-in", flush=True)
    full, *_ = fit_chains(frame, 519, draws, burn)
    diagnostic_tables.append(diagnostics(full, "full EIV"))
    companion, *_ = fit_chains(frame, 520, draws, burn, eiv=False)
    diagnostic_tables.append(diagnostics(companion, "full without EIV"))
    for fold, (train, test) in enumerate(grouped_splits(frame), 1):
        print(f"HB-EIV grouped fold {fold}", flush=True)
        train, test = frame.iloc[train], frame.iloc[test]
        if set(train.programme) & set(test.programme):
            raise RuntimeError("Programme leakage in hierarchical cross-validation")
        chains, scaler, cov_sd, target_sd = fit_chains(train, 521 + fold, draws, burn)
        predictions.append(predict(chains, test, scaler, cov_sd, target_sd, 541 + fold).assign(fold=fold))
        diagnostic_tables.append(diagnostics(chains, f"V4 fold {fold}"))
    return (
        pd.concat(predictions, ignore_index=True), pd.concat(diagnostic_tables, ignore_index=True),
        pd.DataFrame([variance_summary(full, "HB-EIV"), variance_summary(companion, "without EIV")]),
        full, companion,
    )
