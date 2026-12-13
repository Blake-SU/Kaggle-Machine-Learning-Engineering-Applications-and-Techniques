import numpy as np
import scipy.linalg as la
from threadpoolctl import threadpool_limits


def _normal_equations(g, weights, i):
    x, y = g["x"], g["y"]
    w = weights[i] if weights is not None else None
    if "sample_weight" in g:
        w = g["sample_weight"] if w is None else w * g["sample_weight"]
    if w is None:
        a = x.T @ x
        q = x.T @ y
    else:
        a = x.T @ (x * w[:, None])
        q = x.T @ (y * w[:, None])
    return a, q


def hierarchical_solve(groups, alpha, weights=None):
    p = groups[0]["x"].shape[1]
    d = np.full(p, alpha, dtype=float)
    d[0] = alpha * 0.02
    rhs = np.zeros((p, 4))
    mat = np.eye(p) * 1e-4
    local = []
    clusters = {}
    for i, g in enumerate(groups):
        a, q = _normal_equations(g, weights, i)
        a.flat[:: p + 1] += d
        fact = la.cho_factor(a, check_finite=False)
        invd = la.cho_solve(fact, np.diag(d), check_finite=False)
        v = la.cho_solve(fact, q, check_finite=False)
        mm = np.diag(d) - d[:, None] * invd
        rr = d[:, None] * v
        if "cluster" in g:
            key = g["cluster"]
            if key not in clusters:
                clusters[key] = [np.zeros((p, p)), np.zeros((p, 4))]
            clusters[key][0] += mm
            clusters[key][1] += rr
        else:
            mat += mm
            rhs += rr
        local.append((invd, v))
    if clusters:
        e = np.full(p, groups[0]["cluster_alpha"])
        e[0] *= 0.02
        stage = {}
        for key, (mm, rr) in clusters.items():
            mm = mm + np.diag(e)
            fact = la.cho_factor(mm, check_finite=False)
            inve = la.cho_solve(fact, np.diag(e), check_finite=False)
            v = la.cho_solve(fact, rr, check_finite=False)
            mat += np.diag(e) - e[:, None] * inve
            rhs += e[:, None] * v
            stage[key] = (inve, v)
        global_b = la.solve(mat, rhs, assume_a="pos", check_finite=False)
        cluster_b = {key: v + inve @ global_b for key, (inve, v) in stage.items()}
        coefs = [v + invd @ cluster_b[g["cluster"]] for g, (invd, v) in zip(groups, local, strict=True)]
        return coefs, global_b
    global_b = la.solve(mat, rhs, assume_a="pos", check_finite=False)
    coefs = [v + invd @ global_b for invd, v in local]
    return coefs, global_b


def repeat_target(values):
    return values[:, None].repeat(4, axis=1)


def huber_weights(actual, prediction, delta, *, cap=None):
    w = np.minimum(1, delta / np.maximum(np.abs(actual - prediction), 1e-8))
    if cap is not None:
        w[((actual == 0) & (prediction < 0)) | ((actual == cap) & (prediction > cap))] = 1e-7
    return w


def fit_huber(groups, alpha, delta, iterations, *, cap=None):
    with threadpool_limits(limits=4):
        coefs, _ = hierarchical_solve(groups, alpha)
        for _ in range(iterations):
            weights = [
                huber_weights(g["y"][:, 0], g["x"] @ b[:, 0], delta, cap=cap)
                for g, b in zip(groups, coefs, strict=True)
            ]
            coefs, _ = hierarchical_solve(groups, alpha, weights)
    return coefs


def test_values(groups, coefs, size):
    out = np.empty(size)
    for g, b in zip(groups, coefs, strict=True):
        out[g["index"]] = g["z"] @ b[:, 0]
    return np.clip(out, 0, 60)
