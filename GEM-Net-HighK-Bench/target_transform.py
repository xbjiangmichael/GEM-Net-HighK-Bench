# -*- coding: utf-8 -*-
"""目标变换工具：可逆、单调的目标空间变换（log1p / Box-Cox）。

用途：缓解长尾目标的异方差性 —— 让"低值区"与"高值区"的误差量级更接近，
从而让模型在低值区学到的结构可以迁移到高值区（⑤ 同方差目标变换）。

* ``log1p``：现有行为，λ→0 的 Box-Cox 近似（对 y 而非 y+1 的严格 Box-Cox）；
* ``boxcox``：``z = (y^λ − 1)/λ``（λ=0 时退化为 ln y），λ 由训练集上的
  剖面似然（profile likelihood）拟合；变换可逆 ``y = (λz + 1)^(1/λ)``。
"""
from typing import Optional

import numpy as np


def fit_boxcox_lambda(y, lo: float = 0.0, hi: float = 1.5, n_grid: int = 301) -> float:
    """在（训练集）标签上用 Box-Cox 剖面似然拟合 λ。要求 y > 0。

    .. warning::
       **λ 限制在 [0, 1.5]（非负）**。负 λ 的 Box-Cox 是"上界型"变换，
       逆变换 ``(λz+1)^(1/λ)`` 在 ``z = -1/λ`` 处存在**极点**：只要模型预测
       越过该点，还原出的介电常数就会趋于无穷（实测 λ=-0.44 时极点仅 z=2.27，
       导致大量预测被上界裁剪、MAE 从 ~15 恶化到 56）。因此只使用 λ≥0 的一侧。
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    y = y[np.isfinite(y) & (y > 0)]
    if y.size < 10:
        return 0.0
    logy = np.log(y)
    best_lam, best_ll = 0.0, -np.inf
    for lam in np.linspace(lo, hi, n_grid):
        if abs(lam) < 1e-8:
            z = logy
        else:
            z = (np.power(y, lam) - 1.0) / lam
        s2 = float(np.var(z))
        if not np.isfinite(s2) or s2 <= 0:
            continue
        ll = -0.5 * y.size * np.log(s2) + (lam - 1.0) * float(np.sum(logy))
        if ll > best_ll:
            best_ll, best_lam = ll, float(lam)
    return best_lam


def forward_np(y, kind: str = "none", lam: float = 0.0):
    y = np.asarray(y, dtype=np.float64)
    if kind in ("log1p", "log"):
        return np.log1p(y)
    if kind == "boxcox":
        if abs(lam) < 1e-8:
            return np.log(np.clip(y, 1e-12, None))
        return (np.power(np.clip(y, 1e-12, None), lam) - 1.0) / lam
    return y


def inverse_np(z, kind: str = "none", lam: float = 0.0):
    z = np.asarray(z, dtype=np.float64)
    if kind in ("log1p", "log"):
        return np.expm1(z)
    if kind == "boxcox":
        lam = abs(float(lam))  # 只使用非负 λ 一侧（负 λ 有极点，见 fit_boxcox_lambda）
        if lam < 1e-8:
            return np.exp(np.clip(z, -50, 50))
        base = np.clip(lam * z + 1.0, 1e-12, None)
        return np.power(base, 1.0 / lam)
    return z


def inverse_torch(z, kind: str = "none", lam: float = 0.0):
    """torch 版本的逆变换（避免在 GPU 上绕 numpy）。"""
    import torch

    if kind in ("log1p", "log"):
        return torch.expm1(z)
    if kind == "boxcox":
        lam = abs(float(lam))  # 只使用非负 λ 一侧
        if lam < 1e-8:
            return torch.exp(z.clamp(max=50.0))
        base = (lam * z + 1.0).clamp(min=1e-12)
        return base.pow(1.0 / lam)
    return z


def resolve_transform(log_target: bool, target_transform: Optional[str] = None) -> str:
    """统一解析目标变换口径（``log_target`` 是历史开关，等价于 ``log1p``）。"""
    if target_transform and target_transform != "none":
        return str(target_transform)
    return "log1p" if log_target else "none"
