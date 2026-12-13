import numpy as np
import pandas as pd

from .data import RAW


def design(train, test, upstream):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    names = [
        "reference_room",
        "outdoor_gap_mean",
        "outdoor_gap_now",
        "cool_gap",
        "heat_gap",
        "humidity",
        "sin1",
        "cos1",
        "sin2",
        "cos2",
        "history_fraction",
        "window_fraction",
        "cooling_runtime_mean",
        "heating_runtime_mean",
    ]
    values = np.empty((len(raw), len(names)), dtype=np.float32)
    references = np.empty(len(raw), dtype=np.float64)
    desired_room = np.empty(len(raw), dtype=np.float64)
    desired_heat = np.empty(len(raw), dtype=np.float64)
    predicted_cooling = np.empty(len(raw), dtype=np.float64)
    fallback = train[RAW[4:]].median()
    for house, d in raw.groupby("household_id", sort=False):
        d = d.sort_values("timestamp")
        grid = d.set_index("timestamp")[RAW[4:]].asfreq("30min").ffill().bfill().fillna(fallback)
        up = upstream.loc[d.index, ["indoor_temperature", "cooling_energy", "heating_energy"]].copy()
        up.index = d.timestamp
        up = up.reindex(grid.index).ffill()
        assert np.isfinite(up.to_numpy()).all()
        anchor = np.minimum(
            grid.Indoor_CoolSetpoint, np.maximum(grid.Indoor_HeatSetpoint, grid.Outdoor_Temperature + 10)
        )
        reference = up.indoor_temperature.shift(6).fillna(anchor)
        runtime = up[["cooling_energy", "heating_energy"]].copy()
        known = train.loc[train.household_id == house].set_index("timestamp")
        runtime.loc[known.index, ["cooling_energy", "heating_energy"]] = known[
            ["cooling_energy", "heating_energy"]
        ]
        cold_mean = runtime.cooling_energy.rolling(6, min_periods=1).mean()
        heat_mean = runtime.heating_energy.rolling(6, min_periods=1).mean()
        observed = pd.Series(0.0, index=grid.index)
        observed.loc[d.timestamp] = 1.0
        slot = grid.index.hour.to_numpy() * 2 + grid.index.minute.to_numpy() / 30
        block = pd.DataFrame(
            dict(
                reference_room=reference,
                outdoor_gap_mean=grid.Outdoor_Temperature.rolling(6, min_periods=1).mean() - reference,
                outdoor_gap_now=grid.Outdoor_Temperature - reference,
                cool_gap=grid.Indoor_CoolSetpoint - reference,
                heat_gap=grid.Indoor_HeatSetpoint - reference,
                humidity=grid.Outdoor_Humidity.rolling(6, min_periods=1).mean(),
                sin1=np.sin(2 * np.pi * slot / 48),
                cos1=np.cos(2 * np.pi * slot / 48),
                sin2=np.sin(4 * np.pi * slot / 48),
                cos2=np.cos(4 * np.pi * slot / 48),
                history_fraction=observed.rolling(7, min_periods=1).sum() / 7,
                window_fraction=np.minimum(np.arange(len(grid)) + 1, 6) / 6,
                cooling_runtime_mean=cold_mean,
                heating_runtime_mean=heat_mean,
            ),
            index=grid.index,
        )
        values[d.index] = block.loc[d.timestamp, names].to_numpy(dtype=np.float32)
        references[d.index] = reference.loc[d.timestamp].to_numpy()
        desired_room[d.index] = (up.indoor_temperature - reference).loc[d.timestamp].to_numpy()
        desired_heat[d.index] = (
            (grid.Indoor_HeatSetpoint - 2 / 3 - reference).loc[d.timestamp].to_numpy()
        )
        predicted_cooling[d.index] = (
            up.cooling_energy.rolling(6, min_periods=1).mean().loc[d.timestamp].to_numpy()
        )
    result = pd.DataFrame(values, columns=names)
    result["household_id"] = pd.Categorical(
        raw.household_id, categories=sorted(raw.household_id.unique())
    )
    result["Schedule"] = pd.Categorical(raw.Schedule.fillna("__missing__"))
    assert np.isfinite(values).all()
    return result, dict(
        reference=references,
        desired_room=desired_room,
        desired_heat=desired_heat,
        cooling_mean=predicted_cooling,
    )


def inverse_runtime(response, desired, grid=(0.0, 15.0, 30.0, 60.0)):
    grid = np.asarray(grid)
    monotone = np.maximum.accumulate(response, axis=1)
    result = np.full(len(response), grid[-1], dtype=np.float64)
    result[desired <= monotone[:, 0]] = grid[0]
    for j in range(len(grid) - 1):
        lo, hi = monotone[:, j], monotone[:, j + 1]
        mask = (desired > lo) & (desired <= hi) & (hi > lo)
        result[mask] = grid[j] + (desired[mask] - lo[mask]) / (hi[mask] - lo[mask]) * (
            grid[j + 1] - grid[j]
        )
    return result
