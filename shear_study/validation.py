"""Nested validation, prediction diagnostics and TreeSHAP attribution (§§5, 7)."""

import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import DMatrix, XGBRegressor

from .data import FEATURES, MONOTONE, ROW_INFO

FOLDS = 5
SEED = 42
LEARNERS = ["Ridge", "SVR", "MLP", "RF", "XGBoost", "XGB-mono"]
BOOSTING_GRID = {"n_estimators": [100, 300], "max_depth": [2, 4], "learning_rate": [.03, .10]}


def learner(name):
    if name == "Ridge":
        return Ridge(), {"alpha": [.01, .1, 1, 10, 100]}, True
    if name == "SVR":
        return SVR(kernel="rbf"), {"C": [.3, 1, 3, 10], "epsilon": [.05, .15], "gamma": ["scale", .01]}, True
    if name == "MLP":
        return MLPRegressor(random_state=SEED, max_iter=1000), {
            "hidden_layer_sizes": [(32, 16), (64, 32)], "alpha": [.001, .01, .1],
        }, True
    if name == "RF":
        return RandomForestRegressor(random_state=SEED, n_jobs=1, n_estimators=200), {
            "max_depth": [5, 10, None], "min_samples_leaf": [1, 3],
        }, False
    constraints = tuple(int(feature in MONOTONE) for feature in FEATURES)
    return XGBRegressor(
        objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=1,
        monotone_constraints=constraints if name == "XGB-mono" else None,
    ), BOOSTING_GRID, False


def grouped_splits(frame):
    splitter = GroupKFold(n_splits=FOLDS)
    return splitter.split(frame, groups=frame.programme)


def fit(name, train):
    estimator, grid, scale = learner(name)
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", estimator),
    ]
    search = GridSearchCV(
        Pipeline(steps), {f"model__{key}": value for key, value in grid.items()},
        cv=GroupKFold(n_splits=FOLDS), scoring="neg_mean_squared_error", error_score="raise",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(train[FEATURES], np.log(train.vf), groups=train.programme)
    convergence_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    other_warnings = sorted({str(w.message) for w in caught if not issubclass(w.category, ConvergenceWarning)})
    return search, convergence_warnings, other_warnings


def experiments(frame, pair_a, pair_b):
    a = frame.loc[frame.database.eq("A")]
    b = frame.loc[frame.database.eq("B")]
    for db, part in [("DB-A", a), ("DB-B", b)]:
        random = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        for regime, splits in [("V1", random.split(part)), ("V2", grouped_splits(part))]:
            for i, (train, test) in enumerate(splits, 1):
                yield regime, i, part.iloc[train], {db: part.iloc[test]}
    a_unique = a.loc[~a.shared_candidate]
    b_unique = b.loc[~b.shared_candidate]
    yield "V3", 1, a_unique, {"A->B": b_unique}
    yield "V3", 1, b_unique, {"B->A": a_unique}
    for i, (train, test) in enumerate(grouped_splits(frame), 1):
        yield "V4", i, frame.iloc[train], {"merged": frame.iloc[test]}
    # Use the same physical specimens, ordered identically, for both scores.
    included = (
        pair_a.record_id.isin(a.record_id) & pair_b.record_id.isin(b.record_id)
    )
    yield "V5", 1, a_unique, {"curation A": pair_a.loc[included].reset_index(),
                              "curation B": pair_b.loc[included].reset_index()}


def range_and_siblings(train, test):
    # Ignore an unobserved value when checking its range. Flag missing data separately.
    observed = test[FEATURES]
    outside = observed.lt(train[FEATURES].min()) | observed.gt(train[FEATURES].max())
    return pd.DataFrame({
        "outside_training_range": outside.any(axis=1).to_numpy(),
        "outside_features": outside.apply(lambda row: "|".join(row.index[row]), axis=1).to_numpy(),
        "programme_in_training": test.programme.isin(train.programme).to_numpy(),
        "specimen_key_in_training": test.specimen_key.isin(train.specimen_key).to_numpy(),
        "any_missing_feature": observed.isna().any(axis=1).to_numpy(),
    })


def shap_values(search, frame):
    fitted = search.best_estimator_
    values = fitted[:-1].transform(frame[FEATURES])
    matrix = DMatrix(values, feature_names=FEATURES)
    contributions = fitted["model"].get_booster().predict(matrix, pred_contribs=True)
    if not np.allclose(contributions.sum(axis=1), search.predict(frame[FEATURES]), atol=2e-5):
        raise RuntimeError("TreeSHAP contributions do not reconstruct the log prediction")
    return pd.DataFrame(contributions[:, :-1], columns=FEATURES).assign(record_id=frame.record_id.to_numpy())


def evaluate_fold(regime, fold, train, tests):
    label = "+".join(tests)
    print(f"{regime} {label} fold {fold} | training {len(train)} rows", flush=True)
    predictions = []
    tuning = []
    pooled_shap = []
    split_rows = []
    checks = {}
    for name, test in tests.items():
        extras = range_and_siblings(train, test)
        checks[name] = extras
        if regime in {"V2", "V4"} and extras.programme_in_training.any():
            raise RuntimeError(f"Programme leakage in {regime} {name} fold {fold}")
        if regime in {"V3", "V5"} and extras.specimen_key_in_training.any():
            raise RuntimeError(f"Specimen leakage in {regime} {name}")
        for role, partition in [("train", train), ("test", test)]:
            split_rows.append(partition[["record_id", "programme"]].assign(
                regime=regime, subset=name, fold=fold, role=role,
            ))
    for model_name in LEARNERS:
        search, mlp_warnings, other_warnings = fit(model_name, train)
        tuning.append({
            "regime": regime, "subset": label, "fold": fold, "model": model_name,
            "n_train": len(train), "inner_log_mse": -search.best_score_,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
            "convergence_warnings": mlp_warnings, "other_warnings": " | ".join(other_warnings),
        })
        for subset, test in tests.items():
            prediction_log = search.predict(test[FEATURES])
            rows = test[ROW_INFO + ["vf"]].reset_index(drop=True).assign(
                regime=regime, subset=subset, fold=fold, model=model_name,
                prediction_log=prediction_log, prediction_kn=np.exp(prediction_log),
            )
            predictions.append(pd.concat([rows, checks[subset]], axis=1))
            if regime == "V4" and model_name == "XGBoost":
                pooled_shap.append(shap_values(search, test).assign(fold=fold))
    return predictions, split_rows, pooled_shap, tuning


def run_validation(frame, pair_a, pair_b, jobs):
    folds = experiments(frame, pair_a, pair_b)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs)(delayed(evaluate_fold)(*fold) for fold in folds)
    predictions, splits, shap, parameters = zip(*results)
    tables = tuple(pd.concat([table for fold in kind for table in fold], ignore_index=True)
                   for kind in [predictions, splits, shap])
    tuning = pd.DataFrame([row for fold in parameters for row in fold])
    return tables, tuning


def metrics(observed, predicted):
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    screen = observed >= 5
    ratio = predicted[screen] / observed[screen]
    return {
        "n": len(observed), "n_ratio": int(screen.sum()),
        "r2_kn": r2_score(observed, predicted) if len(observed) >= 2 else np.nan,
        "r2_log": r2_score(np.log(observed), np.log(predicted))
        if len(observed) >= 2 and (predicted > 0).all() else np.nan,
        "mean_ratio": ratio.mean() if len(ratio) else np.nan,
        "median_ratio": np.median(ratio) if len(ratio) else np.nan,
        "cov_ratio": ratio.std(ddof=1) / ratio.mean() if len(ratio) >= 2 and ratio.mean() > 0 else np.nan,
        "unconservative_pct": 100 * (ratio > 1).mean() if len(ratio) else np.nan,
    }


def score_predictions(predictions, keys):
    rows = []
    for values, group in predictions.groupby(keys, sort=False):
        if not isinstance(values, tuple):
            values = (values,)
        rows.append({
            **dict(zip(keys, values)), **metrics(group.vf, group.prediction_kn),
            "outside_pct": 100 * group.outside_training_range.mean(),
            "programme_in_training_pct": 100 * group.programme_in_training.mean(),
        })
    return pd.DataFrame(rows)


def shap_rankings(frame, pooled):
    ranking = pooled[FEATURES].abs().mean().rename("pooled_oof_mean_abs_shap").to_frame()
    for database in ["A", "B"]:
        part = frame.loc[frame.database.eq(database)]
        fitted, _, _ = fit("XGBoost", part)
        values = shap_values(fitted, part)[FEATURES].abs().mean()
        ranking[f"{database}_mean_abs_shap"] = values
        ranking[f"{database}_rank"] = values.rank(method="average")
    a, b = ranking.A_rank, ranking.B_rank
    ranking["rank_shift_B_vs_A"] = a - b
    return ranking.rename_axis("feature").reset_index().sort_values("A_rank"), {
        "spearman": float(spearmanr(a, b).statistic),
        "kendall": float(kendalltau(a, b).statistic),
        "shared_top_5": len(set(a.nsmallest(5).index) & set(b.nsmallest(5).index)),
    }
