import numpy as np
import pandas as pd
from numba import njit

from ..thermal import DOUBLE as SETTINGS
from ..thermal import INPUTS

STATS = ["air", "wall", "cool_duty", "heat_duty"]
SUBSTEPS = 6
DELTA = 0.25


@njit(cache=False)
def switch_flags(free, cooling, heating, previous_cool, previous_heat):
    heat = (free < heating - DELTA) or (previous_heat and free < heating + DELTA)
    cool = (free > cooling + DELTA) or (previous_cool and free > cooling - DELTA)
    return cool, heat


@njit(cache=False)
def simulate(weather, cooling, heating, settings):
    output = np.empty((len(weather), len(settings) * 4), dtype=np.float32)
    for j in range(len(settings)):
        tau_air, tau_wall, gain, rate = settings[j]
        a = np.exp(-1 / (SUBSTEPS * tau_air))
        b = np.exp(-1 / (SUBSTEPS * tau_wall))
        r = rate / SUBSTEPS
        wall = weather[0] + gain
        air = min(cooling[0], max(heating[0], wall))
        cool_on = False
        heat_on = False
        for i in range(len(weather)):
            forcing = weather[i] + gain
            cool_count = 0
            heat_count = 0
            for _ in range(SUBSTEPS):
                wall = b * wall + (1 - b) * (0.5 * forcing + 0.5 * air)
                free = a * air + (1 - a) * (0.5 * forcing + 0.5 * wall)
                cool_on, heat_on = switch_flags(free, cooling[i], heating[i], cool_on, heat_on)
                air = free + r * ((1.0 if heat_on else 0.0) - (1.0 if cool_on else 0.0))
                cool_count += 1 if cool_on else 0
                heat_count += 1 if heat_on else 0
            output[i, 4 * j] = air
            output[i, 4 * j + 1] = wall
            output[i, 4 * j + 2] = cool_count / SUBSTEPS
            output[i, 4 * j + 3] = heat_count / SUBSTEPS
    return output


def hysteresis(raw, fallback, settings=SETTINGS):
    assert raw.index.equals(pd.RangeIndex(len(raw))) and raw.id.is_unique
    assert not raw.duplicated(["household_id", "timestamp"]).any()
    parameters = np.asarray(settings, dtype=float)
    assert parameters.ndim == 2 and parameters.shape[1] == 4 and np.isfinite(parameters).all()
    assert (parameters[:, :2] > 0).all() and (parameters[:, 3] > 0).all()
    assert set(fallback) == set(INPUTS) and np.isfinite(list(fallback.values())).all()
    names = [f"hysteresis_{j:02d}_{stat}" for j in range(len(settings)) for stat in STATS]
    values = np.empty((len(raw), len(names)), dtype=np.float32)
    for _, rows in raw.groupby("household_id", sort=False):
        rows = rows.sort_values("timestamp")
        grid = rows.set_index("timestamp")[INPUTS].asfreq("30min").ffill().bfill().fillna(fallback)
        index = grid.index.get_indexer(rows.timestamp)
        assert (index >= 0).all()
        weather, cool, heat = [grid[c].to_numpy(dtype=float) for c in INPUTS]
        assert np.isfinite(np.column_stack([weather, cool, heat])).all()
        values[rows.index] = simulate(weather, cool, heat, parameters)[index]
    assert np.isfinite(values).all()
    for j in range(len(settings)):
        assert (
            (values[:, 4 * j + 2 : 4 * j + 4] >= 0) & (values[:, 4 * j + 2 : 4 * j + 4] <= 1.0)
        ).all()
        assert np.allclose(
            values[:, 4 * j + 2 : 4 * j + 4] * SUBSTEPS,
            np.rint(values[:, 4 * j + 2 : 4 * j + 4] * SUBSTEPS),
            rtol=0,
            atol=1e-6,
        )
    return pd.DataFrame(values, columns=names)


BOUNDARY = "__schedule_boundary__"
MISSING = "__schedule_missing__"


def schedule_features(raw):
    raw = raw[["household_id", "timestamp", "Schedule"]].reset_index(drop=True)
    assert not raw.household_id.isna().any() and not raw.timestamp.isna().any()
    assert not raw.duplicated(["household_id", "timestamp"]).any()
    values = raw.Schedule.astype("string")
    assert not values.dropna().isin([BOUNDARY, MISSING]).any()
    values = values.fillna(MISSING).to_numpy(dtype=str)
    timestamps = pd.to_datetime(raw.timestamp, utc=True)
    ticks = (timestamps - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy() / 1800
    numeric = np.zeros((len(raw), 4), dtype=np.float32)
    previous = np.full(len(raw), BOUNDARY, dtype=object)
    following = previous.copy()
    for indices in raw.groupby("household_id", sort=False).indices.values():
        indices = indices[np.argsort(ticks[indices], kind="stable")]
        t = ticks[indices]
        v = values[indices]
        starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
        run = np.cumsum(np.r_[0, (v[1:] != v[:-1]).astype(int)])
        anchor = starts[run]
        has_previous = run > 0
        has_next = run < len(starts) - 1
        next_start = starts[np.minimum(run + 1, len(starts) - 1)]
        elapsed = t - t[anchor]
        remaining = np.where(has_next, t[next_start] - t, 0)
        assert (elapsed >= 0).all() and (remaining >= 0).all()
        numeric[indices] = np.column_stack(
            [np.log1p(elapsed), np.log1p(remaining), has_previous, has_next]
        ).astype(np.float32)
        previous[indices] = np.where(has_previous, v[starts[np.maximum(run - 1, 0)]], BOUNDARY)
        following[indices] = np.where(has_next, v[next_start], BOUNDARY)
    frame = pd.DataFrame(
        numeric,
        columns=[
            "schedule_since_observed_change",
            "schedule_until_observed_change",
            "schedule_has_previous",
            "schedule_has_next",
        ],
    )
    categories = sorted(set(values) | {BOUNDARY})
    frame["schedule_previous"] = pd.Categorical(previous, categories=categories)
    frame["schedule_next"] = pd.Categorical(following, categories=categories)
    return frame


COLUMNS = ["Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]


def observation_features(raw):
    assert isinstance(raw.index, pd.RangeIndex) and raw.index.start == 0 and raw.index.step == 1
    assert raw.household_id.notna().all() and raw.timestamp.notna().all()
    assert not raw.duplicated(["household_id", "timestamp"]).any()
    out = {}
    for column in COLUMNS:
        values = raw[column].to_numpy(dtype=np.float64)
        out[f"observation_{column}_missing"] = (~np.isfinite(values)).astype(np.float32)
        age = np.full(len(raw), np.nan, np.float32)
        for _, d in raw.groupby("household_id", sort=False):
            d = d.sort_values("timestamp")
            rows = d.index.to_numpy()
            valid = np.isfinite(values[rows])
            times = d.timestamp.astype("int64").to_numpy()
            last = np.maximum.accumulate(np.where(valid, np.arange(len(d)), -1))
            supported = last >= 0
            elapsed = (times[supported] - times[last[supported]]) / (1800 * 10**9)
            assert (elapsed >= 0).all()
            age[rows[supported]] = np.log1p(elapsed).astype(np.float32)
        out[f"observation_{column}_age"] = age
    return pd.DataFrame(out, index=raw.index)
