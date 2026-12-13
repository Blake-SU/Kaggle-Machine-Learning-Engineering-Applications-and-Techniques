import numpy as np
import pandas as pd

from ..data import TARGETS


def _add(columns, name, values):
    columns[name] = np.asarray(values, dtype=np.float32)


def _temperature(columns, cool, heat, outdoor, humidity):
    _add(columns, "constant", np.ones(len(outdoor)))
    _add(columns, "cool", (cool - 75) / 10)
    _add(columns, "heat", (heat - 65) / 10)
    _add(columns, "humidity", (humidity - 65) / 30)
    _add(columns, "temperature", (outdoor - 60) / 30)
    for k in range(20, 91, 10):
        _add(columns, f"temp_ramp_{k}", np.clip((outdoor - k) / 10, 0, 1))
    for kind, s, knots in [("cool", cool, range(60, 86, 5)), ("heat", heat, range(50, 76, 5))]:
        for k in knots:
            _add(columns, f"{kind}_ramp_{k}", np.clip((s - k) / 5, 0, 1))
    for prefix, gap in [("coolgap", outdoor - cool), ("heatgap", heat - outdoor)]:
        _add(columns, prefix, gap / 30)
        for k in [-30, -20, -10, 0, 10, 20]:
            _add(columns, f"{prefix}_{k}", np.clip((gap - k) / 10, 0, 1))


def _clock(columns, outdoor, solar_clock, solar_gain):
    slot = (outdoor.index.hour * 2 + outdoor.index.minute / 30).to_numpy()
    solar_slot = slot.copy()
    if solar_clock or solar_gain:
        anomaly = outdoor - outdoor.groupby(outdoor.index.normalize()).transform("mean")
        profile = anomaly.groupby(slot).mean()
        angle = 2 * np.pi * profile.index.to_numpy() / 48
        peak = (
            np.arctan2(np.dot(profile, np.sin(angle)), np.dot(profile, np.cos(angle))) * 48 / (2 * np.pi)
        )
        solar_slot = (slot - peak + 30) % 48
        if solar_clock:
            slot = solar_slot
    for harmonic in [1, 2, 3]:
        _add(columns, f"sin{harmonic}", np.sin(2 * np.pi * harmonic * slot / 48))
        _add(columns, f"cos{harmonic}", np.cos(2 * np.pi * harmonic * slot / 48))
    for weekday in range(1, 7):
        _add(columns, f"dow{weekday}", (outdoor.index.dayofweek == weekday).astype(float))
    return solar_slot


def _thermal_history(columns, cool, heat, outdoor):
    for gain in [0, 10, 20, 30]:
        _add(
            columns,
            f"free_clamped_{gain}",
            (np.minimum(cool, np.maximum(heat, outdoor + gain)) - 70) / 10,
        )
    warm_weight = np.clip((outdoor - 60) / 20, 0, 1)
    for basis in ["cool", "heat", "humidity", "sin1", "cos1", "sin2", "cos2"]:
        _add(columns, f"{basis}_warm", columns[basis] * warm_weight)
    for span in [4, 12, 48, 144]:
        smoothed = outdoor.ewm(span=span, adjust=False).mean()
        _add(columns, f"temp_ewm_{span}", (smoothed - outdoor) / 10)
        for gain in [10, 20, 30]:
            _add(
                columns,
                f"free_ewm{span}_{gain}",
                (np.minimum(cool, np.maximum(heat, smoothed + gain)) - 70) / 10,
            )
    return warm_weight


def _setpoint_changes(columns, cool, heat, outdoor, warm_weight):
    for n in [1, 2, 6, 12, 48]:
        for prefix, s in [("cool", cool), ("heat", heat)]:
            for tag, offset in [("lag", n), ("lead", -n)]:
                delta = (s.shift(offset).ffill().bfill() - s) / 10
                _add(columns, f"{prefix}_{tag}{n}", delta)
                _add(columns, f"{prefix}_{tag}{n}_pos", np.maximum(delta, 0))
        _add(columns, f"temp_lag{n}", (outdoor.shift(n).bfill() - outdoor) / 10)
        _add(columns, f"temp_lead{n}", (outdoor.shift(-n).ffill() - outdoor) / 10)
    for span in [4, 12, 48]:
        for prefix, s in [("cool", cool), ("heat", heat)]:
            _add(columns, f"{prefix}_ewm{span}", (s.ewm(span=span, adjust=False).mean() - s) / 10)
    for basis in ["temp_ewm_12", "temp_ewm_48", "cool_lag1", "heat_lag1", "cool_lead1", "heat_lead1"]:
        _add(columns, f"{basis}_warm", columns[basis] * warm_weight)


def _temperature_interactions(columns, cool, heat, outdoor):
    for k in [30, 40, 50, 60, 70, 80, 90]:
        wt = np.maximum(1 - np.abs(outdoor - k) / 15, 0)
        for prefix, s, knots in [
            ("cool", cool, [65, 70, 75, 80, 85]),
            ("heat", heat, [55, 60, 65, 70, 75]),
        ]:
            for sk in knots:
                _add(columns, f"tensor_{k}_{prefix}{sk}", wt * np.maximum(1 - np.abs(s - sk) / 5, 0))
        for n in [1, 6, 48]:
            for prefix in ["cool", "heat"]:
                _add(columns, f"tensor_{k}_{prefix}_lag{n}", wt * columns[f"{prefix}_lag{n}"])
    for span in [4, 12, 48, 144]:
        smoothed = outdoor.ewm(span=span, adjust=False).mean()
        for k in [35, 45, 55, 65, 75, 85]:
            _add(columns, f"ewmspline_{span}_{k}", np.clip((smoothed - k) / 10, 0, 1))


def _seasonal_features(columns, outdoor):
    day = outdoor.index.dayofyear.to_numpy()
    for harmonic in [1, 2]:
        for kind, fun in [("sin", np.sin), ("cos", np.cos)]:
            annual = fun(2 * np.pi * harmonic * day / 365.25)
            _add(columns, f"annual_{kind}{harmonic}", annual)
            for hour in ["sin1", "cos1"]:
                _add(columns, f"annual_{kind}{harmonic}_{hour}", annual * columns[hour])


def _long_windows(columns, cool, heat, outdoor, humidity):
    for prefix, s in [("cool", cool), ("heat", heat)]:
        for window in [6, 24, 96]:
            for label, vals in [
                ("min", s.rolling(window, min_periods=1).min()),
                ("max", s.rolling(window, min_periods=1).max()),
                ("future_min", s.iloc[::-1].rolling(window, min_periods=1).min().iloc[::-1]),
                ("future_max", s.iloc[::-1].rolling(window, min_periods=1).max().iloc[::-1]),
            ]:
                _add(columns, f"{prefix}_{label}{window}", (vals - s) / 10)
        idx = np.arange(len(s))
        changed = np.r_[True, np.abs(np.diff(s)) > 0.1]
        last = np.maximum.accumulate(np.where(changed, idx, 0))
        future = np.minimum.accumulate(np.where(changed, idx, len(s) - 1)[::-1])[::-1]
        elapsed = idx - last
        until = future - idx
        delta = s.to_numpy() - s.to_numpy()[np.maximum(last - 1, 0)]
        _add(columns, f"{prefix}_since_change", np.log1p(np.minimum(elapsed, 192)) / np.log(193))
        _add(columns, f"{prefix}_until_change", np.log1p(np.minimum(until, 192)) / np.log(193))
        for tau in [2, 6, 24, 96]:
            transient = delta * np.exp(-elapsed / tau) / 10
            _add(columns, f"{prefix}_transient{tau}", transient)
            _add(columns, f"{prefix}_transient_pos{tau}", np.maximum(transient, 0))
    for window in [12, 48, 144]:
        _add(
            columns,
            f"outdoor_min{window}",
            (outdoor.rolling(window, min_periods=1).min() - outdoor) / 20,
        )
        _add(
            columns,
            f"outdoor_max{window}",
            (outdoor.rolling(window, min_periods=1).max() - outdoor) / 20,
        )
        _add(
            columns,
            f"humidity_ewm{window}",
            (humidity.ewm(span=window, adjust=False).mean() - humidity) / 30,
        )


def _moisture(columns, cool, outdoor, humidity):
    tc = (outdoor - 32) * 5 / 9
    gamma = np.log(humidity.clip(1, 100) / 100) + 17.625 * tc / (243.04 + tc)
    dew = 243.04 * gamma / (17.625 - gamma) * 9 / 5 + 32
    vapor = humidity / 100 * 6.112 * np.exp(17.67 * tc / (243.5 + tc))
    cc = (cool - 32) * 5 / 9
    room_vapor = 0.5 * 6.112 * np.exp(17.67 * cc / (243.5 + cc))
    for span in [1, 12, 48, 144]:
        dd = dew.ewm(span=span, adjust=False).mean()
        vv = vapor.ewm(span=span, adjust=False).mean()
        _add(columns, f"dewpoint_{span}", (dd - 50) / 30)
        _add(columns, f"vapor_{span}", vv / 20)
        _add(columns, f"latent_proxy_{span}", np.maximum(vv - room_vapor, 0) / 20)
        for k in [20, 30, 40, 50, 60, 70]:
            _add(columns, f"dewpoint_{span}_ramp{k}", np.clip((dd - k) / 10, 0, 1))
    for k in [20, 30, 40, 50, 60, 70, 80]:
        _add(
            columns,
            f"humidity_temp_{k}",
            np.maximum(1 - np.abs(outdoor - k) / 15, 0) * (humidity - 50) / 50,
        )


def _solar_gain(columns, cool, heat, outdoor, humidity, solar_slot):
    sun = np.maximum(np.cos(2 * np.pi * (solar_slot - 24) / 48), 0)
    amplitude = (
        outdoor.rolling(48, center=True, min_periods=1).max()
        - outdoor.rolling(48, center=True, min_periods=1).min()
    ) / 20
    smoothed = outdoor.ewm(span=48, adjust=False).mean()
    proxies = {"clock": sun, "range": sun * amplitude, "dry": sun * (1 - humidity.to_numpy() / 100)}
    for label, values in proxies.items():
        series = pd.Series(values, index=outdoor.index)
        for span in [1, 6, 24, 96]:
            gain = series.ewm(span=span, adjust=False).mean()
            _add(columns, f"solar_proxy_{label}_{span}", gain)
            _add(columns, f"solar_heat_{label}_{span}", gain * (heat - outdoor) / 30)
            _add(
                columns,
                f"solar_room_{label}_{span}",
                (np.minimum(cool, np.maximum(heat, smoothed + 10 + 10 * gain)) - 70) / 10,
            )
    _add(columns, "solar_daily_range", amplitude)
    for fun, label in [(np.sin, "sin"), (np.cos, "cos")]:
        _add(
            columns,
            f"solar_annual_{label}",
            sun * fun(2 * np.pi * outdoor.index.dayofyear.to_numpy() / 365.25),
        )


def features(rows, *, tensor=False, extended=False, solar_clock=False, moisture=False, solar_gain=False):
    rows = rows.sort_values("timestamp").copy()
    raw = ["Indoor_CoolSetpoint", "Indoor_HeatSetpoint", "Outdoor_Temperature", "Outdoor_Humidity"]
    grid = rows.set_index("timestamp")[raw].asfreq("30min").ffill().bfill()
    cool = grid[raw[0]].clip(45, 100)
    heat = grid[raw[1]].clip(40, 85)
    outdoor = grid[raw[2]].clip(-40, 120)
    humidity = grid[raw[3]].clip(0, 100)
    columns = {}

    _temperature(columns, cool, heat, outdoor, humidity)
    solar_slot = _clock(columns, outdoor, solar_clock, solar_gain)
    warm_weight = _thermal_history(columns, cool, heat, outdoor)
    _setpoint_changes(columns, cool, heat, outdoor, warm_weight)
    if tensor:
        _temperature_interactions(columns, cool, heat, outdoor)
    if extended:
        _seasonal_features(columns, outdoor)
        _long_windows(columns, cool, heat, outdoor, humidity)
    if moisture:
        _moisture(columns, cool, outdoor, humidity)
    if solar_gain:
        _solar_gain(columns, cool, heat, outdoor, humidity, solar_slot)
    matrix = pd.DataFrame(columns, index=grid.index).loc[rows.timestamp].to_numpy(np.float64)
    schedule = rows.Schedule.fillna("__MISSING__").astype(str)
    cats = ["Home", "Sleep", "Away", "__MISSING__", "__CUSTOM__"]
    schedule = schedule.where(schedule.isin(cats[:-1]), "__CUSTOM__")
    matrix = np.column_stack([matrix, *[(schedule == s).to_numpy(float) for s in cats]])
    names = list(columns) + [f"schedule_{s}" for s in cats]
    return matrix, names, rows


def households(train, test):
    for (house, tr), (other, te) in zip(
        train.groupby("household_id"), test.groupby("household_id"), strict=True
    ):
        if house != other:
            raise ValueError("訓練及測試的住戶不一致。")
        yield int(house), tr, te


def design_groups(train, test, **options):
    for hh, tr, te in households(train, test):
        joined = pd.concat([tr, te], ignore_index=True)
        x, names, _ = features(joined, **options)
        n = len(tr)
        yield (
            dict(
                hh=hh,
                x=x[:n].copy(),
                z=x[n:].copy(),
                y=tr[TARGETS].to_numpy(float, copy=True),
                index=te.index.to_numpy(int),
            ),
            names,
        )


def build(train, test, **options):
    groups = []
    for group, columns in design_groups(train, test, **options):
        groups.append(group)
        names = columns
    return groups, names
