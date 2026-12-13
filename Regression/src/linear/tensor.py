import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .solver import hierarchical_solve, huber_weights, repeat_target, test_values


def fit_tensor(groups, *, equipment=None, square_root=False):
    if equipment is not None:

        def cluster(group):
            model = equipment[group["hh"]]
            return int(model["heat_ratio"] > 0.1 or model["background"] >= 15)

        groups = [dict(g, cluster=cluster(g), cluster_alpha=10.0) for g in groups]
    if square_root:
        transformed = []
        for g in groups:
            y = g["y"].copy(order="K")
            y[:, 1:] = np.sqrt(y[:, 1:])
            transformed.append(dict(g, y=y))
        groups = transformed
    alpha, delta, ceil, iterations = (
        (10.0, 0.2, np.sqrt(60), 15) if square_root else (30.0, 1.0, 60.0, 12)
    )
    with threadpool_limits(limits=4):
        coefs, _ = hierarchical_solve(groups, alpha)
        for target in [2] if square_root or equipment is not None else [1, 2]:
            items = [dict(g, y=repeat_target(g["y"][:, target])) for g in groups]
            current = [repeat_target(b[:, target]) for b in coefs]
            for _ in range(iterations):
                weights = [
                    huber_weights(g["y"][:, 0], g["x"] @ b[:, 0], delta, cap=ceil)
                    for g, b in zip(items, current, strict=True)
                ]
                current, _ = hierarchical_solve(items, alpha, weights)
            for b, c in zip(coefs, current, strict=True):
                b[:, target] = c[:, 0]
    return np.asarray(coefs)


def heat_from_tensor(groups, coefs, size, *, square_root=False):
    out = np.empty(size)
    for g, b in zip(groups, coefs, strict=True):
        out[g["index"]] = (g["z"] @ b)[:, 2]
    if square_root:
        out = np.clip(out, 0, np.sqrt(60)) ** 2
    return np.clip(out, 0, 60)


def loss_gradient_hessian(eta, y, scale, cap):
    r = eta - y
    p = expit(r / scale)
    loss = 2 * scale * np.logaddexp(0, r / scale) - r
    grad = 2 * p - 1
    hess = 2 * p * (1 - p) / scale
    lo = y == 0
    pl = expit(eta[lo] / scale)
    loss[lo] = scale * np.logaddexp(0, eta[lo] / scale)
    grad[lo] = pl
    hess[lo] = pl * (1 - pl) / scale
    hi = y == cap
    ph = expit((cap - eta[hi]) / scale)
    loss[hi] = scale * np.logaddexp(0, (cap - eta[hi]) / scale)
    grad[hi] = -ph
    hess[hi] = ph * (1 - ph) / scale
    return loss, grad, np.maximum(hess, 1e-6)


def logistic_heat(groups, initial, size):
    total = sum(len(g["x"]) for g in groups)
    bs = [repeat_target(b[:, 2]) for b in initial]
    glob = np.mean(bs, axis=0)
    pos_errors = []
    for g, b in zip(groups, bs, strict=True):
        mask = (g["y"][:, 2] > 0) & (g["y"][:, 2] < 60)
        pos_errors.extend(np.abs(g["y"][mask, 2] - g["x"][mask] @ b[:, 0]))
    scale = float(np.clip(np.median(pos_errors) / np.log(3), 0.25, 5))
    penalty = np.full(len(glob), 30)
    penalty[0] = 0

    def objective(coefs, shared):
        value = 0.5e-4 * np.square(shared[:, 0]).sum()
        for g, b in zip(groups, coefs, strict=True):
            value += loss_gradient_hessian(g["x"] @ b[:, 0], g["y"][:, 2], scale, 60)[0].sum()
            value += 0.5 * np.dot(penalty, np.square(b[:, 0] - shared[:, 0]))
        return value

    with threadpool_limits(limits=4):
        old_loss = objective(bs, glob)
        for _ in range(15):
            work = []
            weights = []
            for g, b in zip(groups, bs, strict=True):
                eta = g["x"] @ b[:, 0]
                _, grad, w = loss_gradient_hessian(eta, g["y"][:, 2], scale, 60)
                work.append(dict(g, y=repeat_target(eta - grad / w)))
                weights.append(w)
            candidate, cglobal = hierarchical_solve(work, 30, weights)
            step = 1.0
            for _ in range(12):
                fitted = [b + step * (new - b) for b, new in zip(bs, candidate, strict=True)]
                newglobal = glob + step * (cglobal - glob)
                new_loss = objective(fitted, newglobal)
                if new_loss <= old_loss + 1e-6:
                    break
                step *= 0.5
            if new_loss > old_loss + 1e-6:
                break
            change = old_loss - new_loss
            bs, glob = fitted, newglobal
            old_loss = new_loss
            if change / total < 1e-7:
                break
    return test_values(groups, bs, size)
