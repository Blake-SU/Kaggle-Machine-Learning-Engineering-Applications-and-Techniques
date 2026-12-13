import numpy as np
import pandas as pd

from .data import RAW, TARGETS


def _add_history(f, t, c, h, r):
    for prefix, s in [("out", t), ("cool", c), ("heat", h), ("rh", r)]:
        spans = [4, 12, 48, 144] if prefix in ["out", "rh"] else [4, 12, 48]
        for span in spans:
            sm = s.ewm(span=span, adjust=False).mean()
            f[f"{prefix}_ewm{span}"] = sm
            f[f"{prefix}_ewmdiff{span}"] = sm - s
        if prefix != "rh":
            for lag in [1, 2, 6, 12, 48]:
                f[f"{prefix}_lag{lag}"] = s.shift(lag).bfill() - s
                f[f"{prefix}_lead{lag}"] = s.shift(-lag).ffill() - s


def _add_changes(f, c, h):
    for prefix, s in [("cool", c), ("heat", h)]:
        pos = np.arange(len(s))
        changed = np.r_[True, np.abs(np.diff(s)) > 0.1]
        previous = np.maximum.accumulate(np.where(changed, pos, 0))
        future = np.minimum.accumulate(np.where(changed, pos, len(s))[::-1])[::-1]
        future = np.r_[future[1:], len(s)]
        elapsed = pos - previous
        f[f"{prefix}_since"] = np.log1p(elapsed)
        f[f"{prefix}_until"] = np.log1p(future - pos)
        jump = s.to_numpy() - s.to_numpy()[np.maximum(previous - 1, 0)]
        for tau in [2, 6, 24, 96]:
            f[f"{prefix}_transient{tau}"] = jump * np.exp(-elapsed / tau)
        for w in [6, 24, 96]:
            f[f"{prefix}_min{w}"] = s.rolling(w, min_periods=1).min() - s
            f[f"{prefix}_max{w}"] = s.rolling(w, min_periods=1).max() - s


def _add_load(f, t, c, h):
    for w in [12, 48, 144]:
        f[f"out_min{w}"] = t.rolling(w, min_periods=1).min()
        f[f"out_max{w}"] = t.rolling(w, min_periods=1).max()
    for span in [1, 12, 48, 144]:
        tt = t if span == 1 else t.ewm(span=span, adjust=False).mean()
        f[f"heat_load{span}"] = h - tt
        f[f"cool_load{span}"] = tt - c
        for gain in [10, 20, 30]:
            f[f"free{span}_{gain}"] = np.minimum(c, np.maximum(h, tt + gain))


def temporal_features(train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    raw["_row"] = np.arange(len(raw))
    raw["Schedule"] = raw.Schedule.fillna("__missing__")
    cats = sorted(raw.Schedule.unique())
    parts = []
    medians = train[RAW[4:]].median()
    numeric = RAW[4:]
    for count, (house, d) in enumerate(raw.groupby("household_id", sort=True)):
        d = d.sort_values("timestamp")
        assert not d.timestamp.duplicated().any()
        v = d.set_index("timestamp")[numeric].asfreq("30min").ffill().bfill()
        v = v.fillna(medians)
        c, h, t, r = (v[n] for n in numeric)
        idx = v.index
        f = {}
        for n in numeric:
            f[n] = v[n]
        f["cool_gap"] = t - c
        f["heat_gap"] = h - t
        f["setpoint_band"] = c - h
        slot = idx.hour.to_numpy() * 2 + idx.minute.to_numpy() / 30
        f["slot"] = slot
        f["weekday"] = idx.dayofweek.to_numpy()
        for harmonic in [1, 2, 3]:
            f[f"sin{harmonic}"] = np.sin(2 * np.pi * slot * harmonic / 48)
            f[f"cos{harmonic}"] = np.cos(2 * np.pi * slot * harmonic / 48)
        _add_history(f, t, c, h, r)
        _add_changes(f, c, h)
        _add_load(f, t, c, h)
        block = pd.DataFrame(f, index=idx, dtype=np.float32).loc[d.timestamp].reset_index(drop=True)
        block.index = d["_row"].to_numpy()
        block["household_id"] = house
        block["Schedule"] = pd.Categorical(d.Schedule.to_numpy(), categories=cats)
        parts.append(block)
        if count % 50 == 49:
            print(f"時序特徵已完成 {count + 1}/200 戶。", flush=True)
    result = pd.concat(parts).sort_index()
    result["household_id"] = result.household_id.astype("category")
    assert np.array_equal(result.index, np.arange(len(raw)))
    assert np.isfinite(result.select_dtypes(include="number").to_numpy()).all()
    return result


def add_profiles(x, train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    house = raw.household_id
    stats = train.groupby("household_id")[TARGETS].agg(["mean", "median", "std", "max"])
    weather = train.groupby("household_id").Outdoor_Temperature.agg(["min", "mean", "max", "std"])
    for agg in weather:
        x[f"profile_train_weather_{agg}"] = house.map(weather[agg]).astype("float32")
    cold_exposure = (train.Outdoor_Temperature < 50).groupby(train.household_id).sum()
    x["profile_cold_observations"] = np.log1p(house.map(cold_exposure)).astype("float32")
    span = train.groupby("household_id").timestamp.agg(["min", "max"])
    days = (span["max"] - span["min"]).dt.total_seconds() / 86400
    x["profile_history_days"] = house.map(days).astype("float32")
    for target in TARGETS:
        for agg in ["mean", "median", "std", "max"]:
            x[f"profile_{target}_{agg}"] = house.map(stats[(target, agg)]).astype("float32").fillna(0)
    off = train.loc[(train.cooling_energy == 0) & (train.heating_energy == 0)].copy()
    off["Schedule"] = off.Schedule.fillna("__missing__")
    off["slot_group"] = (off.timestamp.dt.hour // 4).astype(int)
    raw["Schedule"] = raw.Schedule.fillna("__missing__")
    raw["slot_group"] = (raw.timestamp.dt.hour // 4).astype(int)
    fallback = np.full(len(raw), float(off.fan_energy.median()))
    for suffix, keys in [
        ("house", ["household_id"]),
        ("schedule", ["household_id", "Schedule"]),
        ("clock", ["household_id", "Schedule", "slot_group"]),
    ]:
        table = off.groupby(keys).fan_energy.agg(["median", "count", "mean"])
        values = raw[keys].merge(table, on=keys, how="left", sort=False)
        median = values["median"].to_numpy()
        count = values["count"].fillna(0).to_numpy()
        median = np.where(count >= 20, median, fallback)
        x[f"fan_background_{suffix}"] = median.astype("float32")
        x[f"fan_background_{suffix}_count"] = np.log1p(count).astype("float32")
        fallback = median
    off["gain"] = off.indoor_temperature - off.Outdoor_Temperature
    gain = off.groupby("household_id").gain.median()
    x["passive_gain"] = house.map(gain).fillna(off.gain.median()).astype("float32")
    for target in ["cooling_energy", "heating_energy"]:
        active = train.loc[train[target] > 0]
        ratio = active.fan_energy / active[target]
        table = ratio.groupby(active.household_id).median()
        x[f"fan_ratio_{target}"] = house.map(table).fillna(ratio.median()).clip(0, 3).astype("float32")
    return x


def add_moisture_solar(x, train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    t = x.Outdoor_Temperature.to_numpy()
    rh = x.Outdoor_Humidity.clip(1, 100).to_numpy() / 100
    tc = (t - 32) * 5 / 9
    gamma = np.log(rh) + 17.625 * tc / (243.04 + tc)
    x["dewpoint"] = (243.04 * gamma / (17.625 - gamma) * 9 / 5 + 32).astype("float32")
    vapor = rh * 6.112 * np.exp(17.67 * tc / (243.5 + tc))
    x["vapor"] = vapor.astype("float32")
    cc = (x.Indoor_CoolSetpoint.to_numpy() - 32) * 5 / 9
    x["latent"] = np.maximum(vapor - 0.5 * 6.112 * np.exp(17.67 * cc / (243.5 + cc)), 0).astype(
        "float32"
    )
    slot = raw.timestamp.dt.hour.to_numpy() * 2 + raw.timestamp.dt.minute.to_numpy() / 30
    daily = raw.timestamp.dt.floor("D")
    tmp = pd.DataFrame(dict(house=raw.household_id, day=daily, slot=slot, t=t))
    anomaly = tmp.t - tmp.groupby(["house", "day"]).t.transform("mean")
    tmp["a"] = anomaly * np.sin(2 * np.pi * slot / 48)
    tmp["b"] = anomaly * np.cos(2 * np.pi * slot / 48)
    profile = tmp.groupby("house")[["a", "b"]].sum()
    peak = np.arctan2(profile.a, profile.b) * 48 / (2 * np.pi)
    solar_slot = (slot - raw.household_id.map(peak).to_numpy() + 30) % 48
    day = raw.timestamp.dt.dayofyear.to_numpy()
    dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (day - 80) / 365.25)
    angle = 2 * np.pi * (solar_slot - 24) / 48
    for lat in [25, 35, 45, 55]:
        phi = np.deg2rad(lat)
        elev = np.maximum(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(angle), 0)
        x[f"solar{lat}"] = elev.astype("float32")
        x[f"solar{lat}_dry"] = (elev * (1 - rh)).astype("float32")
    x["solar_sin"] = np.sin(2 * np.pi * solar_slot / 48).astype("float32")
    x["solar_cos"] = np.cos(2 * np.pi * solar_slot / 48).astype("float32")
    return x


def background_features(x, train, test):
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    raw["Schedule"] = raw.Schedule.fillna("__missing__")
    raw["clock"] = (raw.timestamp.dt.hour // 4).astype(int)
    raw["phase"] = (raw.timestamp.dt.minute // 30).astype(int)
    off = train.loc[(train.cooling_energy == 0) & (train.heating_energy == 0)].copy()
    off["Schedule"] = off.Schedule.fillna("__missing__")
    off["clock"] = (off.timestamp.dt.hour // 4).astype(int)
    off["phase"] = (off.timestamp.dt.minute // 30).astype(int)
    weights = 2 ** (-(train.timestamp.max() - off.timestamp).dt.total_seconds().to_numpy() / 86400 / 30)
    off["weight"] = weights
    grid = np.arange(121, dtype=float) * 0.25
    keys = ["household_id", "Schedule", "clock", "phase"]
    summaries = {}
    parent_cdfs = {}
    for level in range(1, 5):
        current_cdfs = {}
        rows = []
        for key, d in off.groupby(keys[:level], sort=False):
            key = key if isinstance(key, tuple) else (key,)
            w = d.weight.to_numpy()
            y = d.fan_energy.to_numpy()
            counts = np.bincount(np.rint(y * 4).astype(int), weights=w, minlength=121)
            cdf = np.cumsum(counts) / w.sum()
            neff = w.sum() ** 2 / (w @ w)
            if level > 1:
                parent = parent_cdfs[key[:-1]]
                cdf = parent + neff / (neff + 20) * (cdf - parent)
            current_cdfs[key] = cdf
            pmf = np.diff(np.r_[0, cdf])
            vals = [grid[np.searchsorted(cdf, q).clip(0, 120)] for q in [0.25, 0.5, 0.75, 0.9]]
            vals += [
                float(pmf @ grid),
                float(1 - cdf[0]),
                float(1 - cdf[20]),
                float(1 - cdf[60]),
                float(np.log1p(neff)),
            ]
            rows.append([*key, *vals])
        names = ["q25", "q50", "q75", "q90", "mean", "positive", "over5", "over15", "log_neff"]
        table = pd.DataFrame(rows, columns=[*keys[:level], *names])
        lookup = raw[keys[:level]].merge(table, on=keys[:level], how="left", sort=False)
        assert len(lookup) == len(raw)
        for name in names:
            fallback = summaries.get(
                name, float(off.fan_energy.median()) if name.startswith("q") or name == "mean" else 0
            )
            val = (
                lookup[name]
                .fillna(
                    pd.Series(fallback, index=lookup.index) if not np.isscalar(fallback) else fallback
                )
                .to_numpy(dtype=np.float32)
            )
            summaries[name] = val
            if level in [1, 4]:
                x[f"recent_background_{level}_{name}"] = val
        parent_cdfs = current_cdfs
    return x


def build_features(train, test):
    x = temporal_features(train, test)
    x = add_profiles(x, train, test)
    x = add_moisture_solar(x, train, test)
    x = background_features(x, train, test)
    x["household_order"] = x.household_id.astype("int64")
    return x
