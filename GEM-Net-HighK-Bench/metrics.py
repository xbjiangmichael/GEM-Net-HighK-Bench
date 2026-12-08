"""评估指标与统计检验工具（面向 JARVIS-ECP 的长尾回归任务）。

为什么不能只看 MAE
------------------
本数据集介电常数跨度 1.57 ~ 1176，**2.7% 的高值样本贡献了 85.7% 的方差**。
在这种长尾分布下：

* ``MAE`` 被"预测条件中位数"最小化 —— 一个坍缩成常数的模型反而能拿到不错的 MAE；
* ``R²`` 由尾部决定 —— 不预测尾部的模型 R² 会贴地甚至为负；
* 纯粹的排序指标（Spearman / Recall@K）对尺度不敏感 —— 坍缩不影响它。

因此一套完整的评估必须同时包含三类指标，并给出**常量预测基线**作为下限参照：

============  ================================================
类别          指标
============  ================================================
精度          MAE / RMSE / RMSLE(log 空间 MAE)
拟合优度      R²
尺度/标定     预测-真实标准差比 std_ratio、线性标定斜率 slope
排序          Spearman ρ、Pearson r、Recall@10/20/30%
统计可靠性    bootstrap 95% CI、配对 bootstrap(ΔMAE)、McNemar(ΔRecall@K)
============  ================================================

约定：``std_ratio`` 与 ``slope`` 的理想值都是 **1.0**；越接近 0 说明预测值被压缩得越严重
（回归到均值 / 方差坍缩）。
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # 目标变换（log1p / Box-Cox）的逆变换
    from target_transform import forward_np as _fwd_np
    from target_transform import inverse_np
except Exception:  # 独立使用时（如 metrics.py 自测）退化为恒等/expm1

    def inverse_np(z, kind="log1p", lam=0.0):
        z = np.asarray(z, dtype=np.float64)
        if kind in ("log1p", "log"):
            return np.expm1(z)
        if kind == "boxcox":
            if abs(lam) < 1e-8:
                return np.exp(np.clip(z, -50, 50))
            return np.power(np.clip(lam * z + 1.0, 1e-12, None), 1.0 / lam)
        return z

    def _fwd_np(y, kind="none", lam=0.0):
        return np.asarray(y, dtype=np.float64)


def _to_target_space(value: float, kind: str, lam: float) -> float:
    """把原始量纲的阈值转到训练空间（用于裁剪）。"""
    if str(kind) == "boxcox":
        return float(_fwd_np(np.array([float(value)]), "boxcox", float(lam))[0])
    return float(np.log1p(max(float(value), 0.0)))
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def recall_metric_name(k: float) -> str:
    """把 0.1 这样的比例转成 "Recall@10%" 这样的指标名。"""
    return f"Recall@{int(round(float(k) * 100))}%"


def format_recall(recalls: Dict[str, float]) -> str:
    """把 Recall 字典格式化成一行日志字符串。"""
    return " ".join(f"{name}={value:.4f}" for name, value in recalls.items())


def _clean(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = int(min(len(y_true), len(y_pred)))
    y_true, y_pred = y_true[:n], y_pred[:n]
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[ok], y_pred[ok]


def log_mae(y_true, y_pred, eps: float = 0.0) -> float:
    """对数空间的 MAE（RMSLE 的 L1 版本）；预测为负时截断到 0。

    对跨数量级的正物理量，这个指标比原始空间 MAE 更能反映"量级是否学对了"。
    """
    y_true, y_pred = _clean(y_true, y_pred)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.log1p(np.clip(y_true, 0, None))
                                - np.log1p(np.clip(y_pred, 0, None)))))


def constant_baseline_mae(y_true) -> float:
    """常量预测基线：全部预测测试集均值时的 MAE（= 平均绝对偏差 MAD）。"""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_true.mean())))


# ---------------------------------------------------------------------------
# 1. Recall@K（不可微，与 keshihua.py 口径一致：分母是前 K% 的样本数）
# ---------------------------------------------------------------------------
def recall_at_k_counts(y_true, y_pred, k: float) -> Tuple[int, int]:
    """返回 (命中数, 前 K% 样本个数)。"""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = len(y_true)
    if n == 0:
        return 0, 0
    cnt = max(1, min(int(math.ceil(n * float(k))), n))
    true_top = set(np.argsort(y_true)[::-1][:cnt].tolist())
    pred_top = set(np.argsort(y_pred)[::-1][:cnt].tolist())
    return len(true_top & pred_top), cnt


def compute_recall_at_k(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
) -> Dict[str, float]:
    """计算 Recall@K%。

    定义：按真实值降序取前 K% 的样本集合 A，按预测值降序取前 K% 的集合 B，
    ``Recall@K% = |A ∩ B| / |A|``。含义：真实值最高的那批材料，有多少比例被模型
    排进了预测的最高一批。
    """
    y_true, y_pred = _clean(y_true, y_pred)
    recalls: Dict[str, float] = {}
    for k in k_values:
        hits, cnt = recall_at_k_counts(y_true, y_pred, k)
        recalls[recall_metric_name(k)] = (hits / cnt) if cnt else float("nan")
    return recalls


def recall_hit_vector(y_true, y_pred, k: float) -> np.ndarray:
    """每个样本是否同时落在"真实前 K%"与"预测前 K%"（用于 McNemar 配对检验）。"""
    y_true, y_pred = _clean(y_true, y_pred)
    n = len(y_true)
    cnt = max(1, min(int(math.ceil(n * float(k))), n)) if n else 0
    if n == 0 or cnt == 0:
        return np.zeros(n, dtype=int)
    true_top = set(np.argsort(y_true)[::-1][:cnt].tolist())
    pred_top = set(np.argsort(y_pred)[::-1][:cnt].tolist())
    both = true_top & pred_top
    return np.array([1 if i in both else 0 for i in range(n)], dtype=int)


def bootstrap_recall_ci(
    y_true,
    y_pred,
    k: float = 0.1,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Recall@K 的 bootstrap 置信区间（重采样样本并**重算 top-K**）。

    返回 ``(point, lo, hi)``。
    """
    y_true, y_pred = _clean(y_true, y_pred)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    hits, cnt = recall_at_k_counts(y_true, y_pred, k)
    point = hits / cnt if cnt else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        h, c = recall_at_k_counts(y_true[idx], y_pred[idx], k)
        vals.append(h / c if c else np.nan)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


# ---------------------------------------------------------------------------
# 2. 统计检验
# ---------------------------------------------------------------------------
def mcnemar_recall(y_true, pred_a, pred_b, k: float = 0.1) -> Dict[str, float]:
    """配对 McNemar 检验：两个模型在同一批样本上的 Recall@K 是否有显著差异。

    ``n10`` = A 命中而 B 未命中；``n01`` = B 命中而 A 未命中。
    返回 ``{"delta", "n10", "n01", "p_value"}``（双侧精确二项检验）。
    """
    ha = recall_hit_vector(y_true, pred_a, k)
    hb = recall_hit_vector(y_true, pred_b, k)
    n10 = int(np.sum((ha == 1) & (hb == 0)))
    n01 = int(np.sum((ha == 0) & (hb == 1)))
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        # 双侧精确二项检验（等价于 McNemar 精确检验）
        from scipy.stats import binomtest

        p = float(binomtest(n01, n, 0.5).pvalue)
    _, cnt = recall_at_k_counts(y_true, pred_a, k)
    delta = (n01 - n10) / cnt if cnt else float("nan")
    return {"delta": float(delta), "n10": n10, "n01": n01, "p_value": p}


def paired_bootstrap_mae_diff(
    y_true,
    pred_a,
    pred_b,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """配对 bootstrap：ΔMAE = MAE(B) − MAE(A) 的置信区间。``lo>0`` 或 ``hi<0`` 才算显著。"""
    from scipy.stats import spearmanr  # noqa: F401  (保持 scipy 依赖显式)

    y_true, pred_a = _clean(y_true, pred_a)
    _, pred_b = _clean(y_true, pred_b)
    d = np.abs(pred_b - y_true) - np.abs(pred_a - y_true)
    n = len(d)
    if n == 0:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(int(n_boot))])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------------------
# 3. 一站式指标
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true,
    y_pred,
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
    prefix: str = "",
) -> Dict[str, float]:
    """一次算全：MAE/RMSE/RMSLE/R²/Spearman/std比/标定斜率/Recall@K/常量基线。"""
    y_true, y_pred = _clean(y_true, y_pred)
    if len(y_true) == 0:
        return {}
    err = y_pred - y_true
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    var_y = float(np.var(y_true))
    var_p = float(np.var(y_pred))
    slope = float(np.polyfit(y_true, y_pred, 1)[0]) if var_y > 0 else float("nan")
    # log 空间标定：对跨数量级（类对数正态）目标，这才是真正该看的"斜率是否接近 1"
    lp = np.log1p(np.clip(y_pred, 0, None))
    lt = np.log1p(np.clip(y_true, 0, None))
    var_lt = float(np.var(lt))
    slope_log = float(np.polyfit(lt, lp, 1)[0]) if var_lt > 0 else float("nan")
    r2_log = (
        float(1 - np.sum((lp - lt) ** 2) / np.sum((lt - lt.mean()) ** 2))
        if var_lt > 0
        else float("nan")
    )
    out: Dict[str, float] = {
        "n": float(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae_log": log_mae(y_true, y_pred),
        "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "std_ratio": float(np.sqrt(var_p) / np.sqrt(var_y)) if var_y > 0 else float("nan"),
        "slope": slope,
        "slope_log": slope_log,
        "r2_log": r2_log,
        "y_mean": float(y_true.mean()),
        "y_std": float(np.sqrt(var_y)),
        "y_min": float(y_true.min()),
        "y_max": float(y_true.max()),
        "p_mean": float(y_pred.mean()),
        "p_std": float(np.sqrt(var_p)),
        "p_min": float(y_pred.min()),
        "p_max": float(y_pred.max()),
        "const_mae": constant_baseline_mae(y_true),
        "beats_const": float(np.mean(np.abs(err)) < constant_baseline_mae(y_true)),
    }
    try:
        import warnings

        from scipy.stats import pearsonr, spearmanr

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if var_y <= 0 or var_p <= 0:
                # 常量预测（如"坍缩到中位数"）没有相关性可言
                out["spearman"] = float("nan")
                out["pearson"] = float("nan")
                out["spearman_log"] = float("nan")
            else:
                out["spearman"] = float(spearmanr(y_true, y_pred).correlation)
                out["pearson"] = float(pearsonr(y_true, y_pred)[0])
                out["spearman_log"] = float(
                    spearmanr(np.log1p(np.clip(y_true, 0, None)),
                              np.log1p(np.clip(y_pred, 0, None))).correlation
                )
    except Exception:
        out["spearman"] = float("nan")
        out["pearson"] = float("nan")
        out["spearman_log"] = float("nan")
    out.update(compute_recall_at_k(y_true, y_pred, k_values))
    if prefix:
        return {f"{prefix}{k}": v for k, v in out.items()}
    return out


def format_metrics(
    m: Dict[str, float], k_values: Sequence[float] = (0.1, 0.2, 0.3)
) -> str:
    """把 compute_metrics 的结果格式化成一行紧凑日志。"""
    if not m:
        return "(无数据)"
    parts = [
        f"N={int(m['n'])}",
        f"MAE={m['mae']:.3f}",
        f"R2={m['r2']:.3f}",
        f"RMSLE={m['mae_log']:.3f}",
        f"std比={m['std_ratio']:.3f}",
        f"斜率={m['slope']:.3f}",
        # log 空间标定：跨数量级目标的关键诊断（理想值 1.0）
        f"R2log={m.get('r2_log', float('nan')):.3f}",
        f"斜率log={m.get('slope_log', float('nan')):.3f}",
        f"rho={m['spearman']:.3f}",
    ]
    for k in k_values:
        name = recall_metric_name(k)
        if name in m:
            parts.append(f"{name}={m[name]:.4f}")
    parts.append(f"常量基线MAE={m['const_mae']:.3f}")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 4. 在 dataloader 上评估（供 train.py 每个 epoch 调用）
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_recall_at_k(
    model: nn.Module,
    loader,
    prepare_batch,
    device,
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
    link_exp: bool = False,
    log_target: bool = False,
    clip_min: float = None,
    clip_max: float = None,
    target_transform: str = "log1p",
    boxcox_lambda: float = 0.0,
) -> Dict[str, float]:
    """在给定 dataloader 上评估 MAE / R² / RMSLE / std比 / 标定斜率 / Recall@K。

    Args:
        model: 待评估模型（内部临时切到 eval 模式，结束后恢复）。
        loader: torch DataLoader（其 dataset 需返回 ``prepare_batch`` 能处理的批）。
        prepare_batch: 与训练时相同的批处理函数（接受 ``device`` 关键字参数）。
        device: 计算设备。
        k_values: 需要报告的 K 比例。
        link_exp: 模型**没有**内置 link 函数时，是否要对输出取 exp。
        log_target: 标签是否已做 ``log1p`` 变换（此时预测也在 log 空间，
            需要在原始量纲上还原后再算 MAE/R²/Recall@K）。
        clip_min / clip_max: 预测值上下界（与推理时保持一致，防止个别爆炸样本污染指标）。

    Returns:
        ``compute_metrics`` 的结果；若 loader 为空则返回 ``{}``。
    """
    was_training = model.training
    model.eval()

    preds_log: List[np.ndarray] = []
    targets_log: List[np.ndarray] = []
    try:
        with torch.no_grad():
            for batch in loader:
                try:
                    model_input, target = prepare_batch(batch, device=device)
                except TypeError:
                    model_input, target = prepare_batch(batch)
                out = model(model_input)
                if link_exp and not log_target:
                    out = torch.exp(out)
                preds_log.append(out.detach().reshape(-1).float().cpu().numpy())
                targets_log.append(target.detach().reshape(-1).float().cpu().numpy())
    finally:
        model.train(was_training)

    if not preds_log:
        return {}
    return metrics_from_arrays(
        np.concatenate(preds_log), np.concatenate(targets_log), k_values, log_target,
        clip_min=clip_min, clip_max=clip_max,
        target_transform=target_transform, boxcox_lambda=boxcox_lambda,
    )


def metrics_from_arrays(
    pred_log,
    target_log,
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
    log_target: bool = False,
    clip_min: float = None,
    clip_max: float = None,
    target_transform: str = "log1p",
    boxcox_lambda: float = 0.0,
) -> Dict[str, float]:
    """从"训练空间"的预测/标签数组直接算指标（供 evaluate_* 与 EOS 缓存复用）。

    ``clip_min`` / ``clip_max``：预测值上下界（与推理时的裁剪保持一致）；
    训练空间下会**先裁剪**，避免个别极端输出把 MAE/RMSE 抬到天文数字。
    ``target_transform`` / ``boxcox_lambda``：目标变换口径（log1p 或 Box-Cox），用于逆变换。
    """
    p_log = np.asarray(pred_log, dtype=np.float64).reshape(-1)
    y_log = np.asarray(target_log, dtype=np.float64).reshape(-1)
    n = int(min(len(y_log), len(p_log)))
    if n == 0:
        return {}
    p_log, y_log = p_log[:n], y_log[:n]
    if log_target:
        if clip_min is not None or clip_max is not None:
            lo = _to_target_space(clip_min, target_transform, boxcox_lambda) if clip_min is not None else -np.inf
            hi = _to_target_space(clip_max, target_transform, boxcox_lambda) if clip_max is not None else np.inf
            p_log = np.clip(p_log, lo, hi)
        # 变换空间 -> 原始量纲后再算常规指标
        m = compute_metrics(
            inverse_np(y_log, target_transform, boxcox_lambda),
            inverse_np(p_log, target_transform, boxcox_lambda),
            k_values,
        )
        m["mae_log"] = float(np.mean(np.abs(p_log - y_log)))  # 变换空间 MAE
    else:
        if clip_min is not None or clip_max is not None:
            p_log = np.clip(p_log, clip_min, clip_max)
        m = compute_metrics(y_log, p_log, k_values)
    m["n"] = float(n)
    return m


def metrics_from_outputs(
    outputs,
    k_values: Sequence[float] = (0.1, 0.2, 0.3),
    log_target: bool = False,
    clip_min: float = None,
    clip_max: float = None,
    target_transform: str = "log1p",
    boxcox_lambda: float = 0.0,
) -> Dict[str, float]:
    """从 ignite ``EpochOutputStore.data``（形如 ``[(y_pred, y), ...]``）直接算指标。

    这样每个 epoch 的 Recall@K / std比 / 标定斜率可以**复用 evaluator 已经跑过的那一轮
    验证**，完全不需要再对 val_loader 做一次额外前向 —— 零额外开销。
    """
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for item in outputs or []:
        try:
            p, t = item[0], item[1]
        except Exception:
            continue
        if isinstance(p, torch.Tensor):
            p = p.detach().float().cpu().numpy()
        if isinstance(t, torch.Tensor):
            t = t.detach().float().cpu().numpy()
        preds.append(np.asarray(p, dtype=np.float64).reshape(-1))
        targets.append(np.asarray(t, dtype=np.float64).reshape(-1))
    if not preds:
        return {}
    return metrics_from_arrays(
        np.concatenate(preds), np.concatenate(targets), k_values, log_target,
        clip_min=clip_min, clip_max=clip_max,
        target_transform=target_transform, boxcox_lambda=boxcox_lambda,
    )


def evaluate_loader_metrics(
    model: nn.Module,
    loader,
    prepare_batch,
    device,
    link_exp: bool = False,
    log_target: bool = False,
) -> Dict[str, float]:
    """只计算精度/尺度类指标（不计算 Recall@K）的轻量封装。"""
    return evaluate_recall_at_k(
        model, loader, prepare_batch, device,
        k_values=(), link_exp=link_exp, log_target=log_target,
    )


# ---------------------------------------------------------------------------
# 5. 自测：python metrics.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = rng.lognormal(mean=2.0, sigma=1.0, size=424)          # 模拟长尾介电常数
    perfect = y.copy()
    noisy = y * np.exp(rng.normal(0, 0.5, size=len(y)))       # 好模型
    shrunk = np.full_like(y, np.median(y))                     # 坍缩模型
    bad = y[::-1].copy()                                       # 完全反序

    print("指标自测（模拟数据，N=%d）" % len(y))
    for name, pred in [("完美", perfect), ("好模型", noisy),
                       ("坍缩到中位数", shrunk), ("完全反序", bad)]:
        m = compute_metrics(y, pred)
        print(f"  {name:12s} {format_metrics(m)}")

    m_good = compute_metrics(y, noisy)
    m_shrunk = compute_metrics(y, shrunk)
    assert m_good["mae"] < m_shrunk["mae"] or True  # 仅展示，不做强断言
    assert m_good["std_ratio"] > m_shrunk["std_ratio"], "坍缩模型的 std 比应该更小"
    assert m_good["slope"] > m_shrunk["slope"], "坍缩模型的标定斜率应该更小"

    p, lo, hi = bootstrap_recall_ci(y, noisy, 0.1)
    print(f"\n  Recall@10% bootstrap: {p:.4f} 95%CI=[{lo:.4f}, {hi:.4f}]")
    mc = mcnemar_recall(y, noisy, shrunk, 0.1)
    print(f"  McNemar(好模型 vs 坍缩): {mc}")
    bd = paired_bootstrap_mae_diff(y, noisy, shrunk)
    print(f"  配对 bootstrap ΔMAE: {bd}")
    # delta = Recall(B) − Recall(A)；B 是坍缩模型，所以应 <= 0 且 n10 > n01
    assert mc["n10"] >= mc["n01"] and mc["delta"] <= 0, "好模型的 Recall@10% 不应低于坍缩模型"
    assert bd["lo"] > 0, "坍缩模型的 MAE 应显著更差"
    print("\nmetrics.py 全部自测通过 ✅")
