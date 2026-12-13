import numpy as np
import pandas as pd

HOURS = 366 * 24
METERS = 4
STATIC = [
    "site_id",
    "primary_use",
    "square_feet",
    "year_built",
    "floor_count",
    "air_temperature",
    "dew_temperature",
]


def segment_mean(values, segment, selected=None):
    values = np.asarray(values, dtype=np.float64)
    if selected is None:
        selected = np.ones(len(values), dtype=bool)
    else:
        selected = np.asarray(selected, dtype=bool)
    out = values.copy()
    if selected.any():
        groups, inv = np.unique(np.asarray(segment)[selected], return_inverse=True)
        v = values[selected]
        valid = np.isfinite(v)
        count = np.bincount(inv[valid], minlength=len(groups))
        total = np.bincount(inv[valid], weights=v[valid], minlength=len(groups))
        avg = np.divide(total, count, out=np.full(len(groups), np.nan), where=count > 0)
        out[selected] = avg[inv]
    return out.astype(np.float32)


def _run_bounds(starts):
    first = np.flatnonzero(starts).astype(np.int32)
    last = np.append(first[1:], np.int32(len(starts))) - 1
    group = starts.cumsum(dtype=np.int32) - 1
    return first[group], last[group]


def _calendar_features(seq, hour, zero, new_seq, new_obs):
    gap = np.diff(hour, prepend=hour[:1])
    gap[new_seq] = -1
    start, end = _run_bounds(new_obs | (gap != 1))
    length = end - start + 1
    position = np.arange(len(seq), dtype=np.int32) - start
    size = np.bincount(seq)

    def fraction(mask):
        count = np.bincount(seq[mask], minlength=len(size))
        share = np.divide(count, size, out=np.zeros(len(size)), where=size > 0)
        return share.astype(np.float32)[seq]

    return {
        "run_len": length,
        "run_pos": position,
        "run_pos_end": length - 1 - position,
        "is_zero": zero.astype(np.int8),
        "gap_prev": gap.astype(np.float32),
        "s_zero_frac": fraction(zero),
        "s_len": size.astype(np.int32)[seq],
        "s_const_frac": fraction(length >= 24),
        "run_start_doy": (hour[start] // 24 + 1).astype(np.int16),
    }


def _observation_features(building, meter, hour, value, new_seq, new_obs):
    start, end = _run_bounds(new_obs)
    rs, re = hour[start], hour[end]
    first = np.full(int(building.max()) + 1, np.nan, dtype=np.float32)
    last = np.full_like(first, np.nan)
    chilled_zero = (meter == 1) & (value == 0)
    at_start = chilled_zero & (rs == 0)
    at_end = chilled_zero & (re == HOURS - 1)
    first[building[at_start]] = re[at_start]
    last[building[at_end]] = rs[at_end]
    unique_counts = np.empty(len(value), dtype=np.float32)
    edges = np.r_[np.flatnonzero(new_seq), len(value)]
    for a, b in zip(edges[:-1], edges[1:]):
        unique_counts[a:b] = len(np.unique(value[a:b]))
    return {
        "obs_run_len": (end - start + 1).astype(np.float32),
        "obs_run_pos": (np.arange(len(value), dtype=np.int32) - start).astype(np.float32),
        "obs_rs": rs.astype(np.float32),
        "obs_re": re.astype(np.float32),
        "obs_h": hour.astype(np.float32),
        "obs_n_unique": unique_counts,
        "obs_frozen": (~new_obs & (np.diff(hour, prepend=hour[:1]) == 1)).astype(np.float32),
        "obs_m1_first_end": first[building],
        "obs_m1_last_start": last[building],
    }


def _rule_flags(meter, site, zero, features):
    rs, re = features["obs_rs"], features["obs_re"]
    long_zero = zero & (features["obs_run_len"] >= 48)
    last = features["obs_m1_last_start"]
    winter = (features["obs_m1_first_end"] >= 1021) & (last >= 6876) & (last <= 8146)
    return {
        "O1": ((meter == 0) & zero).astype(np.int8),
        "O2": ((site == 0) & (meter == 0) & (features["obs_h"] < 3378)).astype(np.int8),
        "O3": ((meter == 1) & long_zero & ~(winter & ((rs == 0) | (re == HOURS - 1)))).astype(
            np.int8
        ),
        "O4": (np.isin(meter, [2, 3]) & long_zero & ~((rs >= 3003) & (re <= 7476))).astype(np.int8),
    }


def _building_and_site(building, meter, site, hour, is_test, new_seq, features):
    building_hour = building.astype(np.int32) * HOURS + hour
    long_run = features["run_len"] >= 24
    constant = np.bincount(building_hour[long_run], minlength=int(building_hour.max()) + 1)
    features["bld_const_meters"] = constant.astype(np.int8)[building_hour]
    features["bld_n_meters"] = np.bincount(building[new_seq]).astype(np.int8)[building]
    del constant

    pool = site.astype(np.int32) + is_test.astype(np.int32) * (int(site.max()) + 1)
    key = pool * HOURS + hour
    size = int(key.max()) + 1
    by_building = np.empty(int(building.max()) + 1, dtype=np.int32)
    by_building[building[new_seq]] = pool[new_seq]

    def count_buildings(keys):
        distinct = np.unique(keys)
        bucket = by_building[distinct // HOURS] * HOURS + distinct % HOURS
        return np.bincount(bucket, minlength=size)

    nb = count_buildings(building_hour)
    frozen_positive = (features["obs_frozen"] == 1) & (features["is_zero"] == 0)
    nzf = count_buildings(building_hour[frozen_positive])
    electric = meter == 0
    n_elec = np.bincount(key[electric], minlength=size)
    zero_elec = np.bincount(key[electric & (features["is_zero"] == 1)], minlength=size)

    def share(numerator, denominator):
        ratio = np.divide(numerator, denominator, out=np.zeros(size), where=denominator > 0)
        return ratio.astype(np.float32)[key]

    features["obs_site_nb"] = nb.astype(np.float32)[key]
    features["obs_site_share"] = share(nzf, nb)
    features["obs_n_elec"] = n_elec.astype(np.float32)[key]
    features["obs_elec_zero_share"] = share(zero_elec, n_elec)


def _peer_share(mask, key, count):
    total = np.bincount(key[mask], minlength=len(count))
    denominator = count[key] - 1
    return np.divide(
        total[key] - mask,
        denominator,
        out=np.full(len(mask), np.nan),
        where=denominator > 0,
    ).astype(np.float32)


def _segment_context(seq, meter, site, hour, features):
    rs = features["obs_rs"]
    segment = seq.astype(np.int64) * HOURS + rs.astype(np.int64)
    features["_segment"] = segment
    length = features["obs_run_len"]
    selected = length >= 3
    features["run_temp_mean"] = segment_mean(features["air_temperature"], segment, selected)
    features["run_dew_mean"] = segment_mean(features["dew_temperature"], segment, selected)
    key = (site.astype(np.int32) * METERS + meter) * HOURS + hour
    count = np.bincount(key)
    for name, mask in (("zero", features["is_zero"] == 1), ("constant", length >= 24)):
        share = _peer_share(mask, key, count)
        features["peer_" + name] = share
        features["run_peer_" + name] = segment_mean(share, segment, selected)
    features["run_span_missing"] = features["obs_re"] - rs + 1 - length


def build_segments(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if "anomaly" in raw:
        raise ValueError("特徵工程不可帶入 anomaly")
    seq = raw["building_id"].to_numpy(dtype=np.int32) * METERS + raw["meter"].to_numpy()
    hour = ((raw["timestamp"] - pd.Timestamp("2016-01-01")) / pd.Timedelta(hours=1)).to_numpy(
        dtype=np.int32
    )
    order = np.lexsort((hour, seq, raw["is_test"].to_numpy()))
    seq, hour = seq[order], hour[order]

    def sorted_values(column):
        return raw[column].to_numpy()[order]

    building, meter = sorted_values("building_id"), sorted_values("meter")
    site, value = sorted_values("site_id"), sorted_values("meter_reading")
    zero = value == 0
    new_seq = np.r_[True, seq[1:] != seq[:-1]]
    new_obs = new_seq | np.r_[True, value[1:] != value[:-1]]
    features = {"meter": meter, **_calendar_features(seq, hour, zero, new_seq, new_obs)}
    features["doy"] = (hour // 24 + 1).astype(np.int16)
    features["hour"] = (hour % 24).astype(np.int8)
    features["dow"] = raw["timestamp"].dt.dayofweek.to_numpy(dtype=np.int8)[order]
    features.update({name: sorted_values(name) for name in STATIC if name != "primary_use"})
    features["primary_use"] = pd.Categorical(
        raw["primary_use"], categories=sorted(raw["primary_use"].unique())
    )[order]
    obs = _observation_features(building, meter, hour, value, new_seq, new_obs)
    features.update(_rule_flags(meter, site, zero, obs))
    features.update(obs)
    _building_and_site(building, meter, site, hour, sorted_values("is_test"), new_seq, features)
    _segment_context(seq, meter, site, hour, features)
    features["building_id"] = building

    print(f"原始讀值切段完成，共 {new_seq.sum():,} 條序列。", flush=True)
    return pd.DataFrame(features, copy=False), order
