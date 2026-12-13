from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from .design import features, households
from .physics import passive_design, runtime_features

THRESHOLDS = np.arange(0.0, 60.0, 0.25)
EPOCHS = 600


@dataclass
class RuntimeModel:
    coefs: np.ndarray
    thermal: dict | None
    gains: dict | None
    names: list[str]


def runtime_design(raw, hh, thermal, gains, base=None):
    if base is None:
        x, names, _ = features(raw, tensor=True, moisture=True)
    else:
        x, names = base
    if gains is not None:
        x, names = passive_design(x, names, gains[hh])
    if thermal is not None:
        heat = x[:, names.index("heat")] * 10 + 65
        extra, labels = runtime_features(raw, thermal["houses"][hh], heat)
        x = np.column_stack([x, extra])
        names = names + labels
    return x, names


def survival(model, base, raw, hh, i):
    x, names = runtime_design(raw, hh, model.thermal, model.gains, base)
    if names != model.names:
        raise ValueError("運轉分布的輸入欄位順序不符。")
    return np.minimum.accumulate(expit(x @ model.coefs[i]), axis=1)


def median_link(prob):
    return (prob > 0.5).sum(axis=1) * 0.25


def cumulative_loss(logits, labels, loss="logistic"):
    if loss == "logistic":
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if loss == "brier":
        return 2 * (torch.sigmoid(logits) - labels).square()
    raise ValueError(f"Unknown cumulative loss: {loss}")


def threshold_spline_basis(thresholds):
    thresholds = np.asarray(thresholds, dtype=float)
    knots = np.array([0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 59.75])
    assert thresholds[0] == 0 and np.all(np.diff(thresholds) > 0)
    assert thresholds[1] >= knots[0] and thresholds[-1] <= knots[-1]
    basis = np.zeros((len(knots) + 1, len(thresholds)))
    basis[0, 0] = 1
    for i in range(len(knots)):
        basis[i + 1, 1:] = np.interp(thresholds[1:], knots, (np.arange(len(knots)) == i).astype(float))
    assert np.all(basis >= 0) and np.allclose(basis.sum(axis=0), 1)
    return basis, knots


def spline_logits(x, global_slope, local_slope, global_intercept, local_intercept, basis):
    score = torch.bmm(x[:, :, 1:], global_slope[None] + local_slope) @ basis
    return score + global_intercept[None, None, :] + local_intercept[:, None, :]


def spline_coefficients(global_slope, local_slope, global_intercept, local_intercept, basis):
    slopes = (global_slope[None] + local_slope) @ basis
    intercept = global_intercept[None] + local_intercept
    return torch.cat([intercept[:, None, :], slopes], dim=1)


def spline_penalty_sums(global_slope, local_slope, local_intercept, basis):
    expanded_global = global_slope @ basis
    expanded_local = local_slope @ basis
    ridge = expanded_local.square().sum() + 0.02 * local_intercept.square().sum()
    smooth = (
        torch.diff(expanded_global, dim=-1).square().sum()
        + torch.diff(expanded_local, dim=-1).square().sum()
    )
    return ridge, smooth


def make_blocks(train, test, target, thermal, gains):
    blocks = []
    rows = []
    for hh, tr, te in households(train, test):
        raw = pd.concat([tr, te], ignore_index=True)
        x, names = runtime_design(raw, hh, thermal, gains)
        rows.append((x[: len(tr)].astype(np.float32), tr[target].to_numpy()))
    for lo in range(0, len(rows), 16):
        hi = min(lo + 16, len(rows))
        maxn = max(len(x) for x, _ in rows[lo:hi])
        xx = np.zeros((hi - lo, maxn, len(names)), np.float32)
        yy = np.zeros((hi - lo, maxn), np.float32)
        mask = np.zeros((hi - lo, maxn, 1), np.float32)
        for j, (x, y) in enumerate(rows[lo:hi]):
            count = len(x)
            xx[j, :count] = x
            yy[j, :count] = y
            mask[j, :count] = 1
        blocks.append(
            (
                lo,
                hi,
                torch.tensor(xx, device="cuda"),
                torch.tensor(yy, device="cuda"),
                torch.tensor(mask, device="cuda"),
            )
        )
    if sum(int(block[-1].sum().item()) for block in blocks) != len(train):
        raise ValueError("批次列數不符。")
    return blocks, names


def _initial_parameters(initial, tensor_names, names, heating, spline, thresholds, device):
    p, k = len(names), len(thresholds)
    basis = None
    old = np.zeros((len(initial), p))
    source_indices = [names.index(name) for name in tensor_names]
    for i, b in enumerate(initial):
        old[i, source_indices] = b[:, 2 if heating else 1] / 4
    mean = old.mean(axis=0)
    init = np.repeat(mean[:, None], k, axis=1)
    init[0] -= thresholds / 4
    if spline:
        basis_array, _ = threshold_spline_basis(thresholds)
        basis = torch.tensor(basis_array, device=device, dtype=torch.float32)
        heads = len(basis_array)
        global_b = torch.tensor(
            np.repeat(mean[1:, None], heads, axis=1),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        local_b = torch.tensor(
            np.repeat((old - mean)[:, 1:, None], heads, axis=2),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        global_intercept = torch.tensor(init[0], device=device, dtype=torch.float32, requires_grad=True)
        local_intercept = torch.tensor(
            np.repeat((old[:, 0] - mean[0])[:, None], k, axis=1),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        parameters = [global_b, local_b, global_intercept, local_intercept]
    else:
        global_b = torch.tensor(init, device=device, dtype=torch.float32, requires_grad=True)
        local_b = torch.tensor(
            np.repeat((old - mean)[:, :, None], k, axis=2),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        parameters = [global_b, local_b]
    return parameters, basis


def _penalties(global_b, local_b, scale, n, k, basis, local_intercept):
    if basis is not None:
        ridge_sum, smooth_sum = spline_penalty_sums(global_b, local_b, local_intercept, basis)
        ridge = 0.5 * 30 * ridge_sum / (n * k)
        smooth = 0.5 * 10 * smooth_sum / (n * k)
    else:
        ridge = 0.5 * 30 * (local_b.square() * scale[None, :, None]).sum() / (n * k)
        smooth = (
            0.5
            * 10
            * (
                (global_b[1:, 1:] - global_b[1:, :-1]).square().sum()
                + (local_b[:, 1:, 1:] - local_b[:, 1:, :-1]).square().sum()
            )
            / (n * k)
        )
    return ridge, smooth


def fit_runtime(
    train, test, initial, tensor_names, *, thermal=None, gains=None, loss="logistic", spline=False
):
    torch.cuda.empty_cache()
    torch.manual_seed(20261013)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    heating = gains is not None
    target = "heating_energy" if heating else "cooling_energy"
    blocks, names = make_blocks(train, test, target, thermal, gains)
    device = "cuda"
    thresholds = THRESHOLDS
    n = len(train)
    k = len(thresholds)
    p = len(names)
    parameters, basis = _initial_parameters(
        initial, tensor_names, names, heating, spline, thresholds, device
    )
    global_b, local_b = parameters[:2]
    global_intercept, local_intercept = parameters[2:] if spline else (None, None)
    grid = torch.tensor(thresholds, device=device, dtype=torch.float32)

    optimizer = torch.optim.Adam(parameters, lr=0.02)
    penalty_scale = torch.ones(p, device=device)
    penalty_scale[0] = 0.02
    print(f"線性運轉分布 {target}，{p} 欄，{loss}。", flush=True)
    for epoch in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for lo, hi, x, y, mask in blocks:
            if spline:
                eta = spline_logits(
                    x, global_b, local_b[lo:hi], global_intercept, local_intercept[lo:hi], basis
                )
            else:
                eta = torch.bmm(x, global_b[None] + local_b[lo:hi])
            labels = (y[:, :, None] > grid).float()
            value = (cumulative_loss(eta, labels, loss) * mask).sum() / (n * k)
            value.backward()
            loss_sum += float(value.detach())
        ridge, smooth = _penalties(global_b, local_b, penalty_scale, n, k, basis, local_intercept)
        (ridge + smooth).backward()
        optimizer.step()
        if epoch in [420, 540]:
            for item in optimizer.param_groups:
                item["lr"] *= 0.3
        if epoch == 0 or (epoch + 1) % 100 == 0:
            if not np.isfinite([loss_sum, float(ridge.detach()), float(smooth.detach())]).all():
                raise FloatingPointError("運轉分布訓練出現無效數值。")
            print(f"  第 {epoch + 1}/{EPOCHS} 輪，損失 {loss_sum:.12g}。", flush=True)
    if spline:
        coefs = spline_coefficients(global_b, local_b, global_intercept, local_intercept, basis)
    else:
        coefs = global_b[None] + local_b
    return RuntimeModel(coefs.detach().cpu().numpy(), thermal, gains, names)
