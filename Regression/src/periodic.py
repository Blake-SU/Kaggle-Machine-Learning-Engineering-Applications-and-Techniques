import numpy as np
import pandas as pd

SOLAR = [f"solar{lat}{suffix}" for lat in [25, 35, 45, 55] for suffix in ["", "_dry"]]
SPANS = [4, 12, 48]


def solar_memory(raw, solar):
    assert len(raw) == len(solar) and raw.index.equals(pd.RangeIndex(len(raw)))
    assert raw.id.is_unique and not raw.duplicated(["household_id", "timestamp"]).any()
    assert list(solar) == SOLAR and solar.index.equals(raw.index)
    assert (
        np.isfinite(solar.to_numpy()).all() and ((solar.to_numpy() >= 0) & (solar.to_numpy() <= 1)).all()
    )
    columns = [f"{column}_memory{span}" for column in SOLAR for span in SPANS]
    output = np.empty((len(raw), len(columns)), dtype=np.float32)
    for _, rows in raw.groupby("household_id", sort=False):
        rows = rows.sort_values("timestamp")
        values = solar.loc[rows.index].copy()
        values.index = pd.DatetimeIndex(rows.timestamp)
        grid = values.asfreq("30min").ffill()
        index = grid.index.get_indexer(rows.timestamp)
        assert (index >= 0).all()
        for j, column in enumerate(SOLAR):
            for k, span in enumerate(SPANS):
                output[rows.index, j * len(SPANS) + k] = (
                    grid[column].ewm(span=span, adjust=False).mean().to_numpy()[index]
                )
    assert np.isfinite(output).all() and ((output >= 0) & (output <= 1)).all()
    return pd.DataFrame(output, columns=columns)


def calendar_features(timestamp):
    timestamp = pd.Series(pd.to_datetime(timestamp, utc=True)).reset_index(drop=True)
    assert timestamp.notna().all()
    fraction = (
        timestamp.dt.hour.to_numpy() * 3600
        + timestamp.dt.minute.to_numpy() * 60
        + timestamp.dt.second.to_numpy()
    ) / 86400.0
    phase = (timestamp.dt.dayofyear.to_numpy() - 1 + fraction) / np.where(
        timestamp.dt.is_leap_year, 366.0, 365.0
    )
    fields = {}
    for harmonic in [1, 2]:
        for kind, fn in [("sin", np.sin), ("cos", np.cos)]:
            fields[f"calendar_annual_{kind}{harmonic}"] = fn(2 * np.pi * harmonic * phase)
    for annual in ["sin", "cos"]:
        for harmonic in [1, 2]:
            for daily, fn in [("sin", np.sin), ("cos", np.cos)]:
                fields[f"calendar_annual_{annual}1_daily_{daily}{harmonic}"] = fields[
                    f"calendar_annual_{annual}1"
                ] * fn(2 * np.pi * harmonic * fraction)
    result = pd.DataFrame(fields, dtype=np.float64)
    assert result.shape == (len(timestamp), 12) and np.isfinite(result.to_numpy()).all()
    assert (np.abs(result.to_numpy()) <= 1).all()
    return result
