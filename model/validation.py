"""Chronological development, feature comparisons, and reused-holdout evaluation.

This module consumes pregame feature rows; it never downloads or modifies data.
The 2022--2025 outer predictions are out of sample for their individual fits,
but their pooled scores select a feature group. They are therefore development
results, not an unbiased estimate for the selected winner. The 2026 season was
already inspected by this project and is explicitly a reused holdout.
"""

from collections import OrderedDict

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "elo_diff",
    "recent_net_diff",
    "season_net_diff",
    "rest_diff",
    "home_b2b",
    "away_b2b",
]
LABELS = [
    "Team strength",
    "Recent form",
    "Season efficiency",
    "Rest advantage",
    "Home back-to-back",
    "Away back-to-back",
]
FEATURE_GROUPS = OrderedDict(
    [
        ("full", [0, 1, 2, 3, 4, 5]),
        ("elo+schedule", [0, 3, 4, 5]),
        ("season+schedule", [2, 3, 4, 5]),
        ("elo+season+schedule", [0, 2, 3, 4, 5]),
        ("elo+recent+schedule", [0, 1, 3, 4, 5]),
        ("recent+season+schedule", [1, 2, 3, 4, 5]),
    ]
)
C_VALUES = (0.01, 0.1, 1.0, 10.0)
DEVELOPMENT_SEASONS = (2022, 2023, 2024, 2025)
SELECTION_TOLERANCE = 0.002
BOOTSTRAP_SEED = 1729


def _losses(y, probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def calibration(y, probabilities):
    """Disjoint fixed-width bins, with descriptive Wilson observed-rate bounds."""
    y, p = np.asarray(y), np.asarray(probabilities)
    bins = np.minimum((p * 10).astype(int), 9)
    result = []
    for index in range(10):
        mask = bins == index
        n = int(mask.sum())
        if not n:
            continue
        observed = float(y[mask].mean())
        z = 1.96
        denominator = 1 + z * z / n
        center = (observed + z * z / (2 * n)) / denominator
        half = z * np.sqrt(observed * (1 - observed) / n + z * z / (4 * n * n)) / denominator
        result.append(
            dict(
                bin_low=index / 10,
                bin_high=(index + 1) / 10,
                predicted=float(p[mask].mean()),
                observed=observed,
                n=n,
                low=float(max(0, center - half)),
                high=float(min(1, center + half)),
            )
        )
    return result


def metrics(y, probabilities):
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if (
        not len(y)
        or y.shape != p.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError(
            "Metrics require matching nonempty outcomes and finite probabilities in [0, 1]"
        )
    bins = calibration(y, p)
    correct = int(((p >= 0.5) == y).sum())
    return dict(
        n=len(y),
        correct=correct,
        accuracy=correct / len(y),
        log_loss=float(_losses(y, p).mean()),
        brier=float(np.mean((p - y) ** 2)),
        calibration=bins,
        calibration_ece=float(
            sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in bins) / len(y)
        ),
    )


def paired_day_bootstrap(rows, probabilities, reference, repetitions=2000, seed=BOOTSTRAP_SEED):
    """Resample whole dates, preserving pairing and the game-weighted estimand.

    This captures within-day dependence, not all repeated-team or season-level
    dependence. The percentile interval is conditional on these fitted models;
    it does not include tuning, feature-selection, or training uncertainty.
    """
    if (
        repetitions < 1
        or len(rows) == 0
        or len(rows) != len(probabilities)
        or len(rows) != len(reference)
    ):
        raise ValueError(
            "Bootstrap requires aligned nonempty predictions and positive repetitions"
        )
    y = [row["y"] for row in rows]
    differences = _losses(y, probabilities) - _losses(y, reference)
    days, membership = np.unique([row["date"] for row in rows], return_inverse=True)
    sums = np.bincount(membership, weights=differences)
    counts = np.bincount(membership)
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    # Bounded memory even if the archive grows substantially.
    for start in range(0, repetitions, 128):
        draws = rng.integers(0, len(days), size=(min(128, repetitions - start), len(days)))
        samples[start : start + len(draws)] = sums[draws].sum(axis=1) / counts[draws].sum(
            axis=1
        )
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        log_loss_difference=float(differences.mean()),
        low=float(low),
        high=float(high),
        confidence=0.95,
        repetitions=repetitions,
        seed=seed,
        blocks=len(days),
        block_unit="game date",
        direction="negative favors candidate",
        limitation="Conditional on fitted models; excludes model-selection uncertainty and dependence across dates.",
    )


def make_model(indices, c):
    """A pipeline that accepts all six original inputs even for smaller groups."""
    return Pipeline(
        [
            (
                "select",
                ColumnTransformer(
                    [("features", "passthrough", list(indices))], remainder="drop"
                ),
            ),
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=c, penalty="l2", max_iter=2000, random_state=42)),
        ]
    )


def export_coefficients(model, indices):
    scaler, logistic = model.named_steps["scale"], model.named_steps["logistic"]
    selected_weights = logistic.coef_[0] / scaler.scale_
    weights = np.zeros(len(FEATURES))
    weights[list(indices)] = selected_weights
    intercept = logistic.intercept_[0] - np.dot(selected_weights, scaler.mean_)
    return dict(
        features=list(FEATURES),
        labels=list(LABELS),
        weights=weights.tolist(),
        intercept=float(intercept),
        selected_features=[FEATURES[i] for i in indices],
    )


def chronological_split(rows, test_season):
    """Inner validation is the prior season; outer test never enters either fit."""
    inner_train = [r for r in rows if 2018 <= r["season"] < test_season - 1]
    validation = [r for r in rows if r["season"] == test_season - 1]
    test = [r for r in rows if r["season"] == test_season]
    if not inner_train or not validation or not test:
        raise ValueError(f"Missing chronological split for season {test_season}")
    if max(r["date"] for r in inner_train) >= min(r["date"] for r in validation):
        raise ValueError("Inner training dates overlap validation dates")
    if max(r["date"] for r in validation) >= min(r["date"] for r in test):
        raise ValueError("Validation dates overlap outer test dates")
    return inner_train, validation, test


def _bounds(rows):
    return dict(
        n=len(rows),
        seasons=sorted({r["season"] for r in rows}),
        start=min(r["date"] for r in rows),
        end=max(r["date"] for r in rows),
    )


def _fit(rows, indices, c):
    model = make_model(indices, c)
    model.fit(np.asarray([r["x"] for r in rows], dtype=float), [r["y"] for r in rows])
    return model


def _predict(model, rows):
    return model.predict_proba(np.asarray([r["x"] for r in rows], dtype=float))[:, 1]


def _tune(inner_train, validation, indices):
    candidates = []
    for c in C_VALUES:
        model = _fit(inner_train, indices, c)
        score = metrics([r["y"] for r in validation], _predict(model, validation))["log_loss"]
        candidates.append(dict(c=c, log_loss=score))
    # A tie favors stronger regularization; the outer test is never consulted.
    selected = min(candidates, key=lambda item: (item["log_loss"], item["c"]))["c"]
    return selected, candidates


def training_correlations(rows):
    x = np.asarray([r["x"] for r in rows], dtype=float)
    centered = x - x.mean(axis=0)
    denominator = np.outer(np.linalg.norm(centered, axis=0), np.linalg.norm(centered, axis=0))
    correlations = np.divide(
        centered.T @ centered,
        denominator,
        out=np.full((len(FEATURES), len(FEATURES)), np.nan),
        where=denominator > 0,
    )
    correlations = np.clip(correlations, -1, 1)
    return dict(
        training=_bounds(rows),
        features=list(FEATURES),
        matrix=[
            [float(value) if np.isfinite(value) else None for value in row]
            for row in correlations
        ],
        note="Training rows only; null means a constant feature. Correlation alone does not determine feature removal.",
    )


def _standardized_coefficients(model, indices):
    values = np.zeros(len(FEATURES))
    values[list(indices)] = model.named_steps["logistic"].coef_[0]
    return values.tolist()


def coefficient_stability(coefficient_rows, indices):
    values = np.asarray(coefficient_rows)
    result = []
    for index in indices:
        coefficients = values[:, index]
        result.append(
            dict(
                feature=FEATURES[index],
                mean=float(coefficients.mean()),
                std=float(coefficients.std()),
                minimum=float(coefficients.min()),
                maximum=float(coefficients.max()),
                positive_folds=int((coefficients > 0).sum()),
                negative_folds=int((coefficients < 0).sum()),
            )
        )
    return result


def select_candidate(scores, tolerance=SELECTION_TOLERANCE):
    """Prespecified simplicity rule, never selected using the reused holdout."""
    best_loss = min(scores.values())
    eligible = [name for name in FEATURE_GROUPS if scores[name] <= best_loss + tolerance]
    return min(
        eligible,
        key=lambda name: (
            len(FEATURE_GROUPS[name]),
            scores[name],
            list(FEATURE_GROUPS).index(name),
        ),
    )


def run_validation(rows, bootstrap_repetitions=2000):
    """Return model, mask, padded coefficients, JSON-safe report, and 2026 rows.

    Input rows are never modified. Models and scalers are fitted on only the
    training portion appropriate to each chronological split. A future season
    after the already-inspected 2026 season is required for a fresh final test.
    """
    rows = sorted(
        (r for r in rows if 2018 <= r["season"] <= 2026),
        key=lambda r: (r["date"], str(r.get("id", ""))),
    )
    if any(len(r["x"]) != len(FEATURES) or not np.isfinite(r["x"]).all() for r in rows):
        raise ValueError("Each row must contain six finite pregame features")
    if any(r["y"] not in (0, 1) for r in rows):
        raise ValueError("Outcomes must be binary home-win indicators")
    pooled_rows, pooled_home = [], []
    pooled_predictions = {name: [] for name in FEATURE_GROUPS}
    standardized = {name: [] for name in FEATURE_GROUPS}
    folds, correlations = [], []
    for season in DEVELOPMENT_SEASONS:
        inner_train, validation, test = chronological_split(rows, season)
        outer_train = inner_train + validation
        fold = dict(
            test_season=season,
            inner_training=_bounds(inner_train),
            inner_validation=_bounds(validation),
            refit_training=_bounds(outer_train),
            test=_bounds(test),
            candidates={},
        )
        y = [r["y"] for r in test]
        fold_predictions = {}
        for name, indices in FEATURE_GROUPS.items():
            c, tuning = _tune(inner_train, validation, indices)
            model = _fit(outer_train, indices, c)
            p = _predict(model, test)
            coefficients = _standardized_coefficients(model, indices)
            fold["candidates"][name] = dict(
                selected_c=c,
                tuning=tuning,
                metrics=metrics(y, p),
                standardized_coefficients=coefficients,
            )
            pooled_predictions[name].extend(p.tolist())
            standardized[name].append(coefficients)
            fold_predictions[name] = p
        for name in FEATURE_GROUPS:
            fold["candidates"][name]["vs_full"] = paired_day_bootstrap(
                test, fold_predictions[name], fold_predictions["full"], bootstrap_repetitions
            )
            fold["candidates"][name]["vs_elo"] = paired_day_bootstrap(
                test, fold_predictions[name], [r["elo_p"] for r in test], bootstrap_repetitions
            )
        home_rate = float(np.mean([r["y"] for r in outer_train]))
        fold["elo"] = metrics(y, [r["elo_p"] for r in test])
        fold["home"] = metrics(y, [home_rate] * len(test))
        correlations.append(dict(test_season=season, **training_correlations(outer_train)))
        pooled_rows.extend(test)
        pooled_home.extend([home_rate] * len(test))
        folds.append(fold)

    pooled_y = [r["y"] for r in pooled_rows]
    pooled_elo = [r["elo_p"] for r in pooled_rows]
    candidates = {}
    for name, indices in FEATURE_GROUPS.items():
        p = pooled_predictions[name]
        candidates[name] = dict(
            feature_indices=list(indices),
            features=[FEATURES[i] for i in indices],
            feature_count=len(indices),
            metrics=metrics(pooled_y, p),
            vs_full=paired_day_bootstrap(
                pooled_rows, p, pooled_predictions["full"], bootstrap_repetitions
            ),
            vs_elo=paired_day_bootstrap(pooled_rows, p, pooled_elo, bootstrap_repetitions),
            coefficient_stability=coefficient_stability(standardized[name], indices),
        )
    selected = select_candidate(
        {name: entry["metrics"]["log_loss"] for name, entry in candidates.items()}
    )
    indices = FEATURE_GROUPS[selected]

    # Freeze the selected protocol using development only, then score the reused
    # holdout. Its outcomes cannot change the selected feature group, C, or fit.
    inner_train, validation, test = chronological_split(rows, 2026)
    c, tuning = _tune(inner_train, validation, indices)
    final_train = inner_train + validation
    model = _fit(final_train, indices, c)
    probabilities = _predict(model, test)
    if selected == "full":
        full_probabilities = probabilities
        full_c = c
    else:
        full_c, _ = _tune(inner_train, validation, FEATURE_GROUPS["full"])
        full_probabilities = _predict(_fit(final_train, FEATURE_GROUPS["full"], full_c), test)
    test_y = [r["y"] for r in test]
    elo = [r["elo_p"] for r in test]
    heldout_metrics = metrics(test_y, probabilities)
    report = dict(
        model=heldout_metrics,
        elo=metrics(test_y, elo),
        home=metrics(test_y, [np.mean([r["y"] for r in final_train])] * len(test)),
        calibration=heldout_metrics["calibration"],
        train_n=len(final_train),
        validation_n=len(validation),
        selected_c=c,
        validation_candidates=tuning,
        training="2017–18 through 2024–25",
        test_season="2025–26",
        test_start=test[0]["date"],
        test_end=test[-1]["date"],
        selected_model=selected,
        selected_features=[FEATURES[i] for i in indices],
        feature_indices=list(indices),
        protocol=dict(
            training_start_season=2018,
            development_test_seasons=list(DEVELOPMENT_SEASONS),
            inner_validation="Immediately preceding season; fit only on earlier seasons.",
            c_candidates=list(C_VALUES),
            penalty="L2",
            scaling="Training-only StandardScaler for each fit.",
            feature_groups={
                name: [FEATURES[i] for i in mask] for name, mask in FEATURE_GROUPS.items()
            },
            selection_tolerance=SELECTION_TOLERANCE,
            selection_rule="Fewest features within 0.002 pooled development log loss of the best; then lowest log loss.",
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_repetitions=bootstrap_repetitions,
            calibration_note="Fixed probability bins; Wilson bounds are descriptive and do not account for game dependence.",
        ),
        development=dict(
            folds=folds,
            candidates=candidates,
            n=len(pooled_rows),
            elo=metrics(pooled_y, pooled_elo),
            home=metrics(pooled_y, pooled_home),
            interpretation="Each outer prediction is out of sample for its fit. These pooled scores select the feature group, so they are development results, not an unbiased estimate for the selected winner.",
        ),
        overlap=dict(
            training_correlations=correlations,
            final_training_correlations=training_correlations(final_train),
            coefficient_note="Coefficients describe log-odds per training-fold standard deviation, conditional on other included inputs. Fold-specific scales and regularization differ; stability is descriptive, not causal.",
            decision_note="Compare prespecified feature groups on chronological predictions. Correlation by itself is not a removal rule.",
        ),
        holdout=dict(
            status="Previously inspected/reused holdout",
            season=2026,
            inner_training=_bounds(inner_train),
            inner_validation=_bounds(validation),
            refit_training=_bounds(final_train),
            test=_bounds(test),
            full=metrics(test_y, full_probabilities),
            full_selected_c=full_c,
            vs_full=paired_day_bootstrap(
                test, probabilities, full_probabilities, bootstrap_repetitions
            ),
            vs_elo=paired_day_bootstrap(test, probabilities, elo, bootstrap_repetitions),
            interpretation="2026 was previously inspected and is a reused holdout, not a pristine final test. It did not select the feature group or C in this run. Freeze this protocol and log future pregame forecasts for prospective validation.",
        ),
    )
    return dict(
        model=model,
        feature_indices=list(indices),
        coefficients=export_coefficients(model, indices),
        report=report,
        test_rows=[dict(row, p=float(p)) for row, p in zip(test, probabilities)],
    )
