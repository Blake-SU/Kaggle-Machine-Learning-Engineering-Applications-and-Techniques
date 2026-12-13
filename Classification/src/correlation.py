import numpy as np

WEATHER_SIGNATURE_FEATURES = [
    "positive_weather_hour_log_n",
    "positive_weather_hour_load_sd",
    "positive_weather_hour_temp_sd",
    "positive_weather_hour_corr",
    "positive_weather_edge_log_n",
    "positive_weather_edge_corr",
    "positive_weather_day_log_n",
    "positive_weather_day_load_sd",
    "positive_weather_day_temp_sd",
    "positive_weather_day_corr",
    "positive_weather_event_temp_z",
    "positive_weather_event_temp_sd_ratio",
]


def moments(t, z):
    return np.column_stack([np.ones(len(t)), t, z, t * t, z * z, t * z])


def summary(m, min_support):
    n = m[:, 0]
    d = np.maximum(n, 1)
    mx, my = m[:, 1] / d, m[:, 2] / d
    vx = m[:, 3] / d - mx * mx
    vy = m[:, 4] / d - my * my
    tx = (
        128
        * np.finfo(float).eps
        * np.maximum.reduce([np.abs(m[:, 3] / d), mx * mx, np.ones(len(d))])
    )
    ty = (
        128
        * np.finfo(float).eps
        * np.maximum.reduce([np.abs(m[:, 4] / d), my * my, np.ones(len(d))])
    )
    vx = np.where(vx > tx, vx, 0.0)
    vy = np.where(vy > ty, vy, 0.0)
    good = n >= min_support
    sx = np.where(good, np.sqrt(vx), np.nan)
    sy = np.where(good, np.sqrt(vy), np.nan)
    covariance = m[:, 5] / d - mx * my
    corr = np.divide(
        covariance, sx * sy, out=np.full(len(d), np.nan), where=good & (vx > 0) & (vy > 0)
    )
    assert np.all(np.abs(corr[np.isfinite(corr)]) <= 1 + 1e-5)
    return np.log1p(np.maximum(n, 0)), sy, sx, np.clip(corr, -1, 1), np.where(good, mx, np.nan)


def signature_sequence(h, v, temp, length, starts):
    h = np.asarray(h, dtype=np.int64)
    v = np.asarray(v, dtype=float)
    temp = np.asarray(temp, dtype=float)
    assert np.all(np.diff(h) > 0) and np.isfinite(v).all() and np.all(v >= 0)
    _, first, g, count = np.unique(
        starts, return_index=True, return_inverse=True, return_counts=True
    )
    assert np.array_equal(count[g], length)
    k = len(count)

    def grouped(m, ids):
        return np.column_stack([np.bincount(ids, weights=m[:, j], minlength=k) for j in range(6)])

    ref = (v > 0) & (np.asarray(length) < 24) & np.isfinite(temp)
    t = np.where(
        np.isfinite(temp), temp - np.nanmean(temp) if np.isfinite(temp).any() else 0.0, np.nan
    )
    z = np.full(len(v), np.nan)
    if ref.any():
        z[v > 0] = np.log(v[v > 0]) - np.log(v[ref]).mean()
    m = moments(t[ref], z[ref])
    remaining = m.sum(axis=0) - grouped(m, g[ref])
    hn, hs, ht, hc, hm = summary(remaining, 168)
    edge = (np.diff(h) == 1) & ref[1:] & ref[:-1]
    idx = np.flatnonzero(edge)
    em = moments(t[idx + 1] - t[idx], z[idx + 1] - z[idx])
    same = g[idx] == g[idx + 1]
    erem = (
        em.sum(axis=0)
        - grouped(em, g[idx])
        - grouped(em, g[idx + 1])
        + grouped(em[same], g[idx[same]])
    )
    en, _, _, ec, _ = summary(erem, 168)
    day = h // 24
    dn = np.bincount(day[ref], minlength=366)
    dt = np.bincount(day[ref], weights=t[ref], minlength=366)
    dz = np.bincount(day[ref], weights=z[ref], minlength=366)
    daily = np.zeros((366, 6))
    good = dn >= 12
    daily[good] = moments(dt[good] / dn[good], dz[good] / dn[good])
    prefix = np.vstack([np.zeros(6), np.cumsum(daily, axis=0)])
    a = day[first]
    b = np.maximum.reduceat(day, first) + 1
    drem = prefix[-1] - (prefix[b] - prefix[a])
    n, ds, dt, dc, _ = summary(drem, 28)
    finite = np.isfinite(t)
    event = grouped(moments(t[finite], np.zeros(finite.sum())), g[finite])
    _, _, ets, _, etm = summary(event, 24)
    ez = np.divide(etm - hm, ht, out=np.full(k, np.nan), where=ht > 0)
    es = np.divide(ets, ht, out=np.full(k, np.nan), where=ht > 0)
    out = np.column_stack([hn, hs, ht, hc, en, ec, n, ds, dt, dc, ez, es])
    assert not np.isinf(out).any()
    return out[g].astype(np.float32)


PAIR_FIELDS = [
    "ref_log_n",
    "own_sd",
    "peer_sd",
    "corr",
    "event_peer_z",
    "event_peer_sd_ratio",
    "event_coverage",
    "event_peer_active",
    "ref_peer_active",
]
CROSS_SIGNATURE_FEATURES = [f"positive_cross_m{m}_{c}" for m in range(4) for c in PAIR_FIELDS]


def paired_signature(v, peer, length, starts):
    v = np.asarray(v, dtype=float)
    peer = np.asarray(peer, dtype=float)
    length = np.asarray(length)
    starts = np.asarray(starts)
    assert len(v) == len(peer) and np.isfinite(v).all() and (v >= 0).all()
    assert not np.isinf(peer).any() and (peer[np.isfinite(peer)] >= 0).all()
    _, g, count = np.unique(starts, return_inverse=True, return_counts=True)
    assert np.array_equal(count[g], length)
    k = len(count)
    valid = np.isfinite(peer)
    ref = (v > 0) & (length < 24) & valid
    t = peer.copy()
    if valid.any():
        t[valid] -= t[valid].mean()
    z = np.zeros(len(v))
    if ref.any():
        z[ref] = np.log(v[ref])
        z[ref] -= z[ref].mean()

    def grouped(m, ids):
        return np.column_stack([np.bincount(ids, weights=m[:, j], minlength=k) for j in range(6)])

    rm = moments(t[ref], z[ref])
    remaining = rm.sum(axis=0) - grouped(rm, g[ref])
    rn, own_sd, peer_sd, corr, ref_mean = summary(remaining, 168)
    em = grouped(moments(t[valid], np.zeros(valid.sum())), g[valid])
    _, _, event_sd, _, event_mean = summary(em, 24)
    event_z = np.divide(event_mean - ref_mean, peer_sd, out=np.full(k, np.nan), where=peer_sd > 0)
    sd_ratio = np.divide(event_sd, peer_sd, out=np.full(k, np.nan), where=peer_sd > 0)
    active = peer > 0
    event_active_n = np.bincount(g[valid], weights=active[valid], minlength=k)
    event_active = np.divide(event_active_n, em[:, 0], out=np.full(k, np.nan), where=em[:, 0] >= 24)
    ref_active_n = active[ref].sum() - np.bincount(g[ref], weights=active[ref], minlength=k)
    ref_active = np.divide(
        ref_active_n, remaining[:, 0], out=np.full(k, np.nan), where=remaining[:, 0] >= 168
    )
    out = np.column_stack(
        [rn, own_sd, peer_sd, corr, event_z, sd_ratio, em[:, 0] / count, event_active, ref_active]
    )
    assert not np.isinf(out).any()
    return out[g].astype(np.float32)
