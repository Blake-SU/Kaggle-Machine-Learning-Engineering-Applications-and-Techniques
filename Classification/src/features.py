from pathlib import Path

import numpy as np
import pandas as pd

from . import correlation, events, load, long_term, weather
from .columns import BASE_FEATURES
from .segments import HOURS, METERS, build_segments

FEATURES = (
    BASE_FEATURES
    + weather.WEATHER_FEATURES
    + load.TAIL_FEATURES
    + load.LOCAL_FEATURES
    + load.NEARFLAT_FEATURES
    + load.EPISODE_FEATURES
    + events.EXTERIOR_FEATURES
    + events.RECOVERY_FEATURES
    + events.HARMONIC_FEATURES
    + long_term.LONG_FEATURES
    + correlation.WEATHER_SIGNATURE_FEATURES
    + correlation.CROSS_SIGNATURE_FEATURES
)


def _aligned_meters(frame, readings):
    meters = frame.meter.to_numpy()
    grids = np.full((METERS, HOURS), np.nan)
    series = {}
    for meter in np.unique(meters):
        rows = np.flatnonzero(meters == meter)
        block = frame.iloc[rows].copy()
        hours = block.obs_h.to_numpy(np.int64)
        values, columns = load.base_values(
            readings[rows], block.run_pos.to_numpy(), block.run_len.to_numpy()
        )
        block[load.LOAD_BASE] = columns
        positive = values[values > 0]
        scale = np.median(positive) if positive.size else 1.0
        grids[meter, hours] = np.log1p(values / scale)
        series[meter] = (block, hours, values)
    return grids, series


def _sequence_features(block, hours, values, grids, peers):
    lengths = block.obs_run_len.to_numpy()
    starts = block.obs_rs.to_numpy(np.int64)
    ends = block.obs_re.to_numpy(np.int64)
    segments = block["_segment"].to_numpy()
    positive = values > 0
    reference = positive & (lengths < 3)
    tails = [
        load.tail_arrays(block[f"dev_med{w}"].to_numpy(), reference, segments, positive)
        for w in (25, 169)
    ]
    local = load.sequence_features(hours, values)
    score = local[:, load.LOCAL_FEATURES.index("local_673_positive_residual")]
    low = local[:, load.LOCAL_FEATURES.index("low_spell_log_len")] > 0

    width = len(correlation.PAIR_FIELDS)
    cross = np.full((len(block), METERS * width), np.nan, dtype=np.float32)
    for peer in peers:
        cross[:, peer * width : (peer + 1) * width] = correlation.paired_signature(
            values, grids[peer, hours], lengths, starts
        )

    return np.column_stack(
        [
            block[BASE_FEATURES].to_numpy(dtype=np.float64),
            weather.weather_response(values, block["rank_temp"].to_numpy(), lengths, segments),
            *tails,
            local,
            load.nearflat_sequence(hours, values),
            load.episode_sequence(hours, ~positive, np.ones(len(hours), bool), score),
            load.episode_sequence(hours, low, np.isfinite(score), score),
            events.event_exterior(hours, values, starts, ends),
            events.sequence_recovery(hours, values, lengths, starts, ends),
            events.harmonic_sequence(hours, values, segments, lengths),
            long_term.sequence_long_context(hours, values),
            correlation.signature_sequence(
                hours, values, block.air_temperature.to_numpy(), lengths, starts
            ),
            cross,
        ]
    )


def build_features(raw: pd.DataFrame, path: Path) -> np.ndarray:
    if len(FEATURES) != 227 or len(set(FEATURES)) != len(FEATURES):
        raise ValueError("特徵欄位數或名稱有誤。")
    frame, order = build_segments(raw)
    readings = raw.meter_reading.to_numpy()[order]
    frame["primary_use"] = frame.primary_use.cat.codes
    frame["rank_temp"] = weather.temperature_rank(frame)
    buildings = frame.building_id.to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(buildings)) + 1, len(frame)]
    n_buildings = len(bounds) - 1
    with path.open("xb") as output:
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), start=1):
            grids, series = _aligned_meters(frame.iloc[a:b], readings[a:b])
            for meter, (block, hours, values) in series.items():
                peers = set(series) - {meter}
                matrix = _sequence_features(block, hours, values, grids, peers)
                if matrix.shape != (len(block), len(FEATURES)) or np.isinf(matrix).any():
                    raise ValueError(f"建築 {buildings[a]} 的電表 {meter} 特徵異常。")
                matrix.tofile(output)
            if i % 50 == 0 or i == n_buildings:
                print(f"特徵工程完成 {i}/{n_buildings} 棟，共 {b:,} 列。", flush=True)
    if path.stat().st_size != len(raw) * len(FEATURES) * np.dtype(np.float64).itemsize:
        raise ValueError("特徵矩陣寫入不完整。")
    return order
