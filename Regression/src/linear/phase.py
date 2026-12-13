import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .design import households
from .solver import huber_weights


def movement_gate(values, dates):
    index = pd.DatetimeIndex(dates)
    values = np.asarray(values, dtype=float)
    assert len(values) == len(index) > 0 and values.ndim == 1 and np.isfinite(values).all()
    assert index.is_unique and index.is_monotonic_increasing
    series = pd.Series(values, index=index).asfreq("30min").ffill()
    assert index.isin(series.index).all(), "Room timestamps must share a half-hour grid."
    change = series.diff().abs().fillna(0).loc[index].to_numpy()
    return np.clip(change / 0.5, 0, 1)


def phase_features(values, movement):
    phase = np.remainder(values, 1.0)
    base = np.column_stack([f(2 * np.pi * k * phase) for k in range(1, 7) for f in [np.sin, np.cos]])
    movement = np.asarray(movement, dtype=float)
    assert movement.shape == (len(base),) and np.isfinite(movement).all()
    assert np.all((movement >= 0) & (movement <= 1))
    return np.column_stack([base, base * movement[:, None], base * movement[:, None] ** 2])


def solve_phase_effects(groups, global_alpha, local_alpha, weights=None):
    assert global_alpha > 0 and local_alpha > 0
    p = groups[0]["x"].shape[1]
    identity = np.eye(p)
    matrix = global_alpha * identity
    rhs = np.zeros(p)
    local = []
    for i, g in enumerate(groups):
        x, y = g["x"], g["y"]
        w = np.ones(len(x)) if weights is None else weights[i]
        solved = np.linalg.solve(
            x.T @ (x * w[:, None]) + local_alpha * identity,
            np.column_stack([x.T @ (y * w), local_alpha * identity]),
        )
        value, inverse_penalty = solved[:, 0], solved[:, 1:]
        matrix += local_alpha * (identity - inverse_penalty)
        rhs += local_alpha * value
        local.append((value, inverse_penalty))
    shared = np.linalg.solve(matrix, rhs)
    return [v + a @ shared for v, a in local], shared


def calibrate(train, test, solar, extended):
    groups = []
    for hh, tr, te in households(train, test):
        values = 0.5 * solar[hh] + 0.5 * extended[hh]
        dates = pd.DatetimeIndex(tr.timestamp).append(pd.DatetimeIndex(te.timestamp))
        movement = movement_gate(values, dates)
        n = len(tr)
        x = phase_features(values[:n], movement[:n])
        z = phase_features(values[n:], movement[n:])
        groups.append(
            dict(
                x=x,
                y=tr.indoor_temperature.to_numpy() - values[:n],
                z=z,
                index=te.index,
                base=values[n:],
            )
        )
    with threadpool_limits(limits=4):
        coefs, _ = solve_phase_effects(groups, 1000.0, 1000.0)
        for _ in range(30):
            weights = [
                huber_weights(g["y"], g["x"] @ b, 0.1) for g, b in zip(groups, coefs, strict=True)
            ]
            coefs, _ = solve_phase_effects(groups, 1000.0, 1000.0, weights)
    out = np.empty(len(test))
    for g, b in zip(groups, coefs, strict=True):
        out[g["index"]] = g["base"] + g["z"] @ b
    return np.clip(out, 40, 100)
