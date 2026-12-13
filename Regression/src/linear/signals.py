from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from .design import features, households
from .fan_distribution import fan_distribution
from .ordinal import THRESHOLDS, median_link, survival


@dataclass
class RoomSignals:
    gate: np.ndarray
    heat: np.ndarray
    cool: np.ndarray
    names: list[str]


@dataclass
class RuntimeOutputs:
    room: dict
    fan: dict
    fan_cooling: np.ndarray
    thermal_heating: np.ndarray
    cooling: np.ndarray
    weather_heating: np.ndarray


def capped_activity(prob, thresholds, scale=5.0):
    thresholds = np.asarray(thresholds)
    assert np.isclose(thresholds[0], 0) and np.allclose(np.diff(thresholds), 0.25)
    count = int(round(scale / 0.25))
    assert np.isclose(count * 0.25, scale) and len(thresholds) >= count
    survival = np.minimum.accumulate(prob, axis=1)
    return np.clip(survival[:, :count].sum(axis=1) * 0.25 / scale, 0, 1)


def distribution_summaries(prob, thresholds):
    thresholds = np.asarray(thresholds)
    assert np.array_equal(thresholds, np.arange(0, 60, 0.25))
    assert prob.ndim == 2 and prob.shape[1] == len(thresholds)
    survival = np.minimum.accumulate(prob, axis=1)
    assert np.isfinite(survival).all() and ((survival >= 0) & (survival <= 1)).all()
    mean = survival.sum(axis=1) * 0.25
    second = (survival * (2 * thresholds + 0.25)[None, :]).sum(axis=1) * 0.25
    sd = np.sqrt(np.maximum(second - mean**2, 0))
    cdf = 1 - survival
    q25 = (cdf < 0.25).sum(axis=1) * 0.25
    q75 = (cdf < 0.75).sum(axis=1) * 0.25
    median = median_link(survival)
    values = np.column_stack(
        [
            capped_activity(survival, thresholds),
            survival[:, 0],
            survival[:, 20],
            survival[:, 60],
            median / 30,
            mean / 30,
            sd / 30,
            (q75 - q25) / 30,
        ]
    )
    names = ["activity_mean", "positive", "above5", "above15", "median", "mean", "sd", "iqr"]
    return values, names


def distribution_memory(values, names, dates):
    index = pd.DatetimeIndex(dates)
    assert len(index) == len(values) > 0 and index.is_unique and index.is_monotonic_increasing
    assert np.isfinite(values).all()
    indices = [names.index(name) for name in ["mean", "positive"]]
    current = np.asarray(values)[:, indices]
    frame = pd.DataFrame(current, index=index).asfreq("30min").ffill()
    assert index.isin(frame.index).all(), "Timestamps must share a half-hour grid."
    result = []
    labels = []
    for span in [4, 12, 48]:
        filtered = frame.ewm(span=span, adjust=False).mean().loc[index].to_numpy()
        result.append(filtered - current)
        labels.extend([f"{name}_memory_{span}" for name in ["mean", "positive"]])
    return np.column_stack(result), labels


def room_summary(prob, dates):
    values, names = distribution_summaries(prob, THRESHOLDS)
    memory, labels = distribution_memory(values, names, dates)
    return np.column_stack([values, memory]), names + labels


def summarize_runtime(
    train, test, equipment, *, moisture, thermal_cool, thermal_heat, weather_heat, spline_cool
):
    output = RuntimeOutputs({}, {}, *[np.empty(len(test)) for _ in range(4)])
    cutoff = train.timestamp.max()
    for i, (hh, tr, te) in enumerate(households(train, test)):
        raw = pd.concat([tr, te], ignore_index=True)
        base = features(raw, tensor=True, moisture=True)[:2]

        predict = partial(survival, base=base, raw=raw, hh=hh, i=i)

        cold = predict(thermal_cool)
        gate = median_link(cold)
        pooled = (predict(moisture) + cold) / 2
        heat = predict(thermal_heat)
        output.fan[hh] = fan_distribution(tr, raw, equipment[hh], cutoff, pooled, heat)
        output.fan_cooling[te.index] = median_link(pooled[len(tr) :])
        output.thermal_heating[te.index] = median_link(heat[len(tr) :])
        del cold, pooled, heat

        heat = predict(weather_heat)
        cold = predict(spline_cool)
        output.weather_heating[te.index] = median_link(heat[len(tr) :])
        output.cooling[te.index] = median_link(cold[len(tr) :])
        hot_values, labels = room_summary(heat, raw.timestamp)
        cold_values, _ = room_summary(cold, raw.timestamp)
        output.room[hh] = RoomSignals(gate, hot_values, cold_values, labels)
        if (i + 1) % 50 == 0:
            print(f"線性運轉分布與風扇摘要已完成 {i + 1} 戶。", flush=True)
    return output
