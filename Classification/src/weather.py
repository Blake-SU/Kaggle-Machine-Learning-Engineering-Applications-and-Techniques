import numpy as np
import pandas as pd

from .segments import HOURS, segment_mean

WEATHER_FEATURES = [
    "weather_rank",
    "weather_ref_log_n",
    "weather_expected_active",
    "weather_expected_log",
    "weather_log_residual",
    "run_weather_rank",
    "run_weather_expected_active",
    "run_weather_expected_log",
    "run_weather_log_residual",
]


def temperature_rank(frame: pd.DataFrame) -> np.ndarray:
    keys = frame.site_id.to_numpy(np.int32) * HOURS + frame.obs_h.to_numpy(np.int32)
    unique, first = np.unique(keys, return_index=True)
    observations = frame[["site_id", "air_temperature"]].iloc[first]
    ranks = observations.groupby("site_id", sort=False).air_temperature.rank(pct=True)
    lookup = np.full(int(keys.max()) + 1, np.nan)
    lookup[unique] = ranks.to_numpy()
    return lookup[keys]


def weather_response(values, ranks, lengths, segments):
    valid = np.isfinite(ranks)
    bins = np.zeros(len(values), dtype=np.int64)
    bins[valid] = np.minimum((ranks[valid] * 10).astype(np.int64), 9)
    ref = np.flatnonzero(valid & (lengths < 24))
    _, group = np.unique(segments[ref] * 10 + bins[ref], return_inverse=True)

    def exclude_event(weights):
        total = np.bincount(bins[ref], weights=weights, minlength=10)[bins]
        total[ref] -= np.bincount(group, weights=weights)[group]
        return total

    n = exclude_event(np.ones(len(ref)))
    supported = valid & (n >= 24)

    def expectation(weights):
        return np.divide(
            exclude_event(weights), n, out=np.full(len(n), np.nan), where=supported
        ).astype(np.float32)

    logs = np.log1p(values)
    active = np.clip(expectation((values[ref] > 0).astype(float)), 0, 1)
    expected = expectation(logs[ref])
    residual = (logs - expected).astype(np.float32)
    rank = ranks.astype(np.float32)
    support = np.where(valid, np.log1p(n), np.nan).astype(np.float32)
    averages = [
        segment_mean(col, segments, lengths >= 3) for col in (rank, active, expected, residual)
    ]
    return np.column_stack([rank, support, active, expected, residual, *averages])
