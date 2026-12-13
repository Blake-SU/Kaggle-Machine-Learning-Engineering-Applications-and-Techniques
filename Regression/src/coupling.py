import numpy as np
import pandas as pd

PROFILE_COLUMNS = [
    "has_cooling",
    "has_fan",
    "off_fan_median",
    "fan_positive_share",
    "cooling_positive_share",
    "fan_max",
]


def household_profiles(train):
    rows = []
    for household, group in train.groupby("household_id", observed=True, sort=True):
        cold = group.cooling_energy.to_numpy()
        heat = group.heating_energy.to_numpy()
        fan = group.fan_energy.to_numpy()
        off = (cold == 0) & (heat == 0)
        rows.append(
            dict(
                household_id=int(household),
                has_cooling=float((cold > 0).any()),
                has_fan=float((fan > 0).any()),
                off_fan_median=float(np.median(fan[off]) if off.any() else fan.min()) / 30,
                fan_positive_share=float((fan > 0).mean()),
                cooling_positive_share=float((cold > 0).mean()),
                fan_max=float(fan.max()) / 30,
                train_count=len(group),
            )
        )
    return pd.DataFrame(rows).set_index("household_id")


def row_training_arrays(train, profiles):
    order = profiles.index.get_indexer(train.household_id.astype("int64"))
    assert (order >= 0).all()
    frame = profiles[PROFILE_COLUMNS].iloc[order].reset_index(drop=True).astype(np.float32)
    labels = profiles.soft_label.to_numpy()[order]
    weights = (profiles.confidence / profiles.train_count).to_numpy()[order]
    assert len(frame) == len(train) and (weights > 0).all()
    return frame, labels, weights


def interval_terms(y, ratio, runtime, background, eligible):
    y = np.asarray(y, dtype=np.float64)
    value = np.asarray(ratio) * runtime
    upper = eligible & (y <= background)
    lower = eligible & (y >= 30) & ~upper
    point = eligible & ~upper & ~lower
    residual = np.where(point, value - y, 0.0)
    residual = np.where(upper, np.maximum(value - background, 0), residual)
    residual = np.where(lower, np.minimum(value - 30.0, 0), residual)
    violated = point | (upper & (value > background)) | (lower & (value < 30))
    return residual, violated


def ratio_design(train, background):
    runtime = train.heating_energy.to_numpy(dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    eligible = (runtime > 0) & (train.cooling_energy.to_numpy() == 0) & (background < 30)
    frame = pd.DataFrame({"household_id": pd.Categorical(train.household_id)})
    exposure = eligible & (runtime >= 5) & (runtime <= 25) & (runtime >= background + 5)
    support = pd.Series(exposure.astype(int)).groupby(train.household_id.reset_index(drop=True)).sum()
    return frame, runtime, eligible, support


def route_ratios(identified, support, probability):
    identified = np.asarray(identified, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    local = np.asarray(support) >= 20
    assert ((identified >= 0) & (identified <= 3)).all() and (
        (probability >= 0) & (probability <= 1)
    ).all()
    return np.where(local, identified, (probability >= 0.5).astype(float)), local


def cooling_ratio(train, households, *, dtype=np.float32):
    active = train.loc[train.cooling_energy > 0]
    ratio = (active.fan_energy / active.cooling_energy).clip(0, 3)
    q = ratio.groupby(active.household_id).quantile(0.25)
    return households.map(q).fillna(float(ratio.quantile(0.25))).to_numpy(dtype=dtype).astype(np.float64)


CONTEXT = [
    "Indoor_CoolSetpoint",
    "Indoor_HeatSetpoint",
    "Outdoor_Temperature",
    "Outdoor_Humidity",
    "cool_gap",
    "heat_gap",
    "setpoint_band",
    "sin1",
    "cos1",
    "sin2",
    "cos2",
    "out_ewm12",
    "out_ewm48",
    "out_ewm144",
    "dewpoint",
    "vapor",
]


def _runtime_lags(fields, raw, name, values):
    for step in [1, 2, 4]:
        fields[f"{name}_lag{step}"] = np.zeros(len(raw), dtype=np.float64)
    for _, d in raw.groupby("household_id", sort=False):
        d = d.sort_values("timestamp")
        grid = pd.Series(values[d.index], index=d.timestamp).asfreq("30min").ffill()
        for step in [1, 2, 4]:
            previous = grid.shift(step).bfill()
            if len(grid) <= step:
                previous[:] = grid.iloc[0]
            fields[f"{name}_lag{step}"][d.index] = (
                previous.loc[d.timestamp].to_numpy() - values[d.index]
            ) / 30


def compact_frame(raw, context, background, cold, heat):
    background = np.asarray(background, dtype=np.float64)
    cold = np.asarray(cold, dtype=np.float64)
    heat = np.asarray(heat, dtype=np.float64)
    assert len(raw) == len(context) == len(background) == len(cold) == len(heat)
    assert raw.id.is_unique and not raw.duplicated(["household_id", "timestamp"]).any()
    assert np.isfinite(np.column_stack([background, cold, heat])).all()
    assert ((background >= 0) & (background <= 30)).all() and (cold >= 0).all() and (heat >= 0).all()
    runtime = np.clip(cold + heat, 0, 30)
    baseline = np.clip(background + (1 - background / 30) * runtime, 0, 30)
    fields = dict(
        background=background / 30,
        runtime=runtime / 30,
        cold=cold / 30,
        heat=heat / 30,
        union_difference=(baseline - np.maximum(background, runtime)) / 10,
    )
    for name, values in [("cold", cold), ("heat", heat)]:
        active = np.clip(values / 3, 0, 1)
        fields[name + "_active"] = active
        fields[name + "_headroom"] = active * (1 - runtime / 30)
        for knot in [5, 15, 25]:
            fields[f"{name}_ramp{knot}"] = np.clip((values - knot) / 10, 0, 1)
        _runtime_lags(fields, raw, name, values)
    bg = {name: context[name].to_numpy(dtype=np.float64) for name in CONTEXT}
    for knot in [20, 40, 60, 80]:
        bg[f"temperature_ramp{knot}"] = np.clip((bg["Outdoor_Temperature"] - knot) / 20, 0, 1)
    for day in range(7):
        bg[f"weekday{day}"] = (raw.timestamp.dt.dayofweek.to_numpy() == day).astype(float)
    schedule = raw.Schedule.fillna("__missing__").astype(str)
    levels = sorted(schedule.unique())
    for i, value in enumerate(levels):
        bg[f"schedule{i}"] = (schedule == value).to_numpy(dtype=float)
    off = 1 - np.clip(runtime / 5, 0, 1)
    for name, values in bg.items():
        fields["background_" + name] = values
        fields["background_off_" + name] = values * off
    fields["vapor_background"] = bg["vapor"] * (background / 30)
    frame = pd.DataFrame(fields, dtype=np.float32)
    assert np.isfinite(frame.to_numpy()).all() and ((baseline >= 0) & (baseline <= 30)).all()
    return frame, baseline


def prior_inputs(train, identified, support):
    profiles = household_profiles(train)
    profiles["identified_ratio"] = identified.reindex(profiles.index)
    profiles["support_count"] = support.reindex(profiles.index).fillna(0).astype(int)
    known = profiles.support_count >= 20
    proxy = (profiles.identified_ratio > 0.25).astype(float)
    profiles["soft_label"] = np.where(known, proxy, float(proxy[known].mean()))
    profiles["confidence"] = np.where(
        known, 0.05 + 0.95 * profiles.support_count / (profiles.support_count + 20), 0.05
    )
    frame, labels, weights = row_training_arrays(train, profiles)
    return profiles, frame, labels, weights
