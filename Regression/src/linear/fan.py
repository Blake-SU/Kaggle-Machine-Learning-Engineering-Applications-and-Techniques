import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .design import features, households
from .equipment import lookup_background
from .solver import hierarchical_solve, huber_weights


def make_groups(train, test, equipment, cooling, heating, distributions):
    groups = []
    for hh, d, e in households(train, test):
        ti = e.index.to_numpy()
        raw = pd.concat([d, e], ignore_index=True)
        n = len(d)
        cr, hr = equipment[int(hh)]["cool_ratio"], equipment[int(hh)]["heat_ratio"]
        cool = np.r_[d.cooling_energy.to_numpy(), cooling[ti]] * cr
        heat = np.r_[d.heating_energy.to_numpy(), heating[ti]] * hr
        m = equipment[int(hh)]
        bg = []
        for s, ts in zip(raw.Schedule.fillna("__MISSING__"), raw.timestamp, strict=True):
            bg.append(lookup_background(s, ts, m))
        bg = np.array(bg)
        runtime = np.clip(cool + heat, 0, 30)
        base = bg.copy()
        f = {
            "constant": np.ones(len(raw)),
            "bg": bg / 30,
            "runtime": runtime / 30,
            "cool": cool / 30,
            "heat": heat / 30,
            "union_difference": (bg + (1 - bg / 30) * runtime - np.maximum(bg, runtime)) / 10,
        }
        for label, r in [("cool", cool), ("heat", heat)]:
            f[f"{label}_active"] = np.clip(r / 3, 0, 1)
            f[f"{label}_headroom"] = np.clip(r / 3, 0, 1) * (1 - runtime / 30)
            for k in [5, 15, 25]:
                f[f"{label}_ramp{k}"] = np.clip((r - k) / 10, 0, 1)
            ser = pd.Series(r, index=raw.timestamp).asfreq("30min").ffill().bfill()
            for step in [1, 2, 4]:
                previous = ser.shift(step).bfill().loc[raw.timestamp].to_numpy()
                f[f"{label}_lag{step}"] = (previous - r) / 30
        v = (
            raw.set_index("timestamp")[["Outdoor_Temperature", "Outdoor_Humidity"]]
            .asfreq("30min")
            .ffill()
            .bfill()
        )
        tc = (v.Outdoor_Temperature - 32) * 5 / 9
        rh = v.Outdoor_Humidity.clip(1, 100) / 100
        gamma = np.log(rh) + 17.625 * tc / (243.04 + tc)
        dew = (243.04 * gamma / (17.625 - gamma)) * 9 / 5 + 32
        vapor = rh * 6.112 * np.exp(17.67 * tc / (tc + 243.5))
        for span in [1, 12, 48]:
            dd = dew.ewm(span=span, adjust=False).mean().loc[raw.timestamp].to_numpy()
            vv = vapor.ewm(span=span, adjust=False).mean().loc[raw.timestamp].to_numpy()
            f[f"dew_{span}"] = (dd - 50) / 30
            f[f"vapor_{span}"] = vv / 20
            for knot in [20, 40, 60, 70]:
                f[f"dew_{span}_{knot}"] = np.clip((dd - knot) / 10, 0, 1)
            f[f"vapor_{span}_background"] = vv / 20 * (bg / 30)
        raw_x, raw_names, ordered = features(raw, solar_clock=True)
        assert np.array_equal(ordered.id.to_numpy(), raw.id.to_numpy())
        selected = [
            "temperature",
            "cool",
            "heat",
            "humidity",
            "sin1",
            "cos1",
            "sin2",
            "cos2",
            "temp_ewm_12",
            "temp_ewm_48",
            "temp_ewm_144",
        ]
        selected += [name for name in raw_names if name.startswith(("temp_ramp_", "schedule_", "dow"))]
        off = 1 - np.clip(runtime / 5, 0, 1)
        for name in selected:
            value = raw_x[:, raw_names.index(name)]
            f["background_" + name] = value
            f["background_off_" + name] = value * off

        extra, labels = distributions[hh]
        for j, name in enumerate(labels):
            f[name] = extra[:, j]
        xx = np.column_stack(list(f.values()))
        age = (train.timestamp.max() - d.timestamp).dt.total_seconds().to_numpy() / 86400
        groups.append(
            {
                "hh": int(hh),
                "x": xx[:n],
                "z": xx[n:],
                "y": (d.fan_energy.to_numpy() - base[:n])[:, None].repeat(4, axis=1),
                "index": ti,
                "base_train": base[:n],
                "base_test": base[n:],
                "actual": d.fan_energy.to_numpy(),
                "floor_train": runtime[:n],
                "floor_test": runtime[n:],
                "sample_weight": np.exp(-np.log(2) * age / 30.0),
            }
        )

    return groups


def predict_fan(train, test, equipment, cooling, heating, distributions):
    groups = make_groups(train, test, equipment, cooling, heating, distributions)
    with threadpool_limits(limits=4):
        coefs, _ = hierarchical_solve(groups, 100.0)
        for _ in range(30):
            weights = []
            for g, b in zip(groups, coefs, strict=True):
                residual = g["x"] @ b[:, 0]
                full = residual + g["base_train"]
                w = huber_weights(g["y"][:, 0], residual, 0.1)
                w[((g["actual"] == 0) & (full < 0)) | ((g["actual"] == 30) & (full > 30))] = 1e-7
                w[(g["actual"] <= g["floor_train"]) & (full < g["floor_train"])] = 1e-7
                weights.append(w)
            coefs, _ = hierarchical_solve(groups, 100.0, weights)
    out = np.empty(len(test))
    for g, b in zip(groups, coefs, strict=True):
        estimate = g["base_test"] + g["z"] @ b[:, 0]
        out[g["index"]] = np.clip(np.maximum(estimate, g["floor_test"]), 0, 30)
    return out
