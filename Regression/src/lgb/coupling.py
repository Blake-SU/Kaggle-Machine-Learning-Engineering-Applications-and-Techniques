import lightgbm as lgb
import numpy as np
import pandas as pd

from ..coupling import (
    PROFILE_COLUMNS,
    interval_terms,
    prior_inputs,
    ratio_design,
    route_ratios,
)


def ratio_objective(runtime, background, eligible, delta=0.5, penalty=0.01):
    runtime = np.asarray(runtime, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    assert (runtime >= 0).all() and ((background >= 0) & (background <= 30)).all()

    def objective(y, ratio):
        residual, violated = interval_terms(y, ratio, runtime, background, eligible)
        scale = np.sqrt(1 + (residual / delta) ** 2)
        gradient = runtime * residual / scale + eligible * penalty * ratio
        curvature = np.maximum(np.where(violated, runtime**2 / scale, 0.0) + eligible * penalty, 0.01)
        return gradient, curvature

    return objective


def fit_ratio_model(train, background, threads):
    frame, runtime, eligible, support = ratio_design(train, background)
    params = dict(
        n_estimators=200,
        num_leaves=63,
        min_child_samples=20,
        learning_rate=0.1,
        max_delta_step=3.0,
        reg_lambda=0.0,
        verbosity=-1,
        n_jobs=threads,
        force_col_wise=True,
    )
    objective = ratio_objective(runtime, background, eligible)
    estimator = lgb.LGBMRegressor(objective=objective, **params)
    estimator.fit(frame, train.fan_energy.to_numpy())
    model = estimator.booster_
    order = np.sort(train.household_id.unique())
    query = pd.DataFrame(
        {"household_id": pd.Categorical(order, categories=frame.household_id.cat.categories)}
    )
    ratio = np.clip(model.predict(query, num_threads=threads), 0, 3)
    identified = pd.Series(ratio, index=order, name="identified_ratio")
    return identified, support


def heating_ratio(train, background):
    threads = 14
    identified, support = fit_ratio_model(train, background, threads)
    profiles, frame, labels, weights = prior_inputs(train, identified, support)
    params = dict(
        objective="cross_entropy",
        n_estimators=60,
        num_leaves=4,
        max_depth=2,
        min_child_samples=20,
        min_child_weight=1.0,
        reg_lambda=1.0,
        learning_rate=0.05,
        n_jobs=threads,
        verbosity=-1,
        force_col_wise=True,
    )
    estimator = lgb.LGBMRegressor(**params)
    estimator.fit(frame, labels, sample_weight=weights)

    probability = estimator.booster_.predict(
        profiles[PROFILE_COLUMNS].astype(np.float32), num_threads=threads
    )
    ratios, _ = route_ratios(profiles.identified_ratio, profiles.support_count, probability)
    return pd.Series(ratios, index=profiles.index)
