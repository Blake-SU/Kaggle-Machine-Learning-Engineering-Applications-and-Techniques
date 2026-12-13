import numpy as np
import pandas as pd
import xgboost as xgb

from ..coupling import (
    PROFILE_COLUMNS,
    compact_frame,
    cooling_ratio,
    interval_terms,
    prior_inputs,
    ratio_design,
    route_ratios,
)
from ..data import RAW
from ..thermal import simulate_homes
from .base import combine_features, fit


def objective(runtime, background, eligible):
    def gradient(ratio, dm):
        residual, violated = interval_terms(dm.get_label(), ratio, runtime, background, eligible)
        scale = np.sqrt(1 + (residual / 0.5) ** 2)
        grad = runtime * residual / scale + eligible * 0.01 * ratio
        hess = np.maximum(np.where(violated, runtime**2 / scale, 0.0) + eligible * 0.01, 0.01)
        return grad, hess

    return gradient


def heating_ratio(train, background):
    frame, runtime, eligible, support = ratio_design(train, background)
    dm = xgb.QuantileDMatrix(
        frame, label=train.fan_energy.to_numpy(), enable_categorical=True, max_bin=255, nthread=14
    )
    params = dict(
        device="cuda",
        tree_method="hist",
        max_bin=255,
        nthread=14,
        objective="reg:squarederror",
        base_score=0.0,
        eta=0.1,
        grow_policy="lossguide",
        max_depth=0,
        max_leaves=63,
        min_child_weight=0.2,
        reg_lambda=0.0,
        max_delta_step=3.0,
    )
    model = fit(params, dm, 200, objective(runtime, background, eligible))
    order = np.sort(train.household_id.unique())
    query = pd.DataFrame(
        {"household_id": pd.Categorical(order, categories=frame.household_id.cat.categories)}
    )
    dq = xgb.QuantileDMatrix(query, ref=dm, enable_categorical=True, max_bin=255, nthread=14)
    identified = pd.Series(np.clip(model.predict(dq), 0, 3).astype(np.float64), index=order)
    profiles, prior_frame, labels, weights = prior_inputs(train, identified, support)
    dp = xgb.QuantileDMatrix(prior_frame, label=labels, weight=weights, max_bin=255, nthread=14)
    pp = dict(
        device="cuda",
        tree_method="hist",
        max_bin=255,
        nthread=14,
        objective="binary:logistic",
        eta=0.05,
        max_depth=2,
        max_leaves=4,
        min_child_weight=1.0,
        reg_lambda=1.0,
    )
    prior = fit(pp, dp, 60)
    pq = xgb.QuantileDMatrix(
        profiles[PROFILE_COLUMNS].astype(np.float32), ref=dp, max_bin=255, nthread=14
    )
    profiles["probability"] = prior.predict(pq).astype(np.float64)
    profiles["routed_ratio"], profiles["local_route"] = route_ratios(
        profiles.identified_ratio, profiles.support_count, profiles.probability
    )

    return profiles.routed_ratio


def fan_design(train, test, base, cooling, heating, calendar, schedule):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    background = base.recent_background_4_q50.to_numpy(dtype=np.float64)
    ratios = heating_ratio(train, background[: len(train)])
    heat = raw.household_id.map(ratios).to_numpy(dtype=np.float64) * heating
    cold = cooling_ratio(train, raw.household_id, dtype=np.float64) * cooling
    frame, baseline = compact_frame(raw, base, background, cold, heat)
    frame["physics_baseline"] = baseline.astype(np.float32)
    frame["household_id"] = pd.Categorical(raw.household_id)
    frame["Schedule"] = pd.Categorical(raw.Schedule.fillna("__missing__"))
    return combine_features(frame, simulate_homes(train, test, two_state=True), calendar, schedule)
