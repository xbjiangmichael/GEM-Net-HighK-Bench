"""召回率(Recall@K)相关的损失函数 —— 供 GEM-Net (fusion_model) 使用。

本模块提供三件事：

1. **可微的 Recall@K 代理损失** ``RecallAtKLoss``（单 batch 内的 listwise 排序）::

       L = -logsumexp_{i ∈ TopK(y)} z_i  +  logsumexp_{i ∈ All} z_i
       z = (pred - mean(pred)) / (std(pred) + eps) / tau

   第一项把"真实值最高的前 K% 样本"的预测往上推，第二项是 softmax 归一化项。
   最优时高值样本的预测显著大于其它样本，即 Recall@K -> 1。

2. **组合损失** ``CombinedLoss`` = ``MSE + λ_recall × Recall@K + λ_var × 防坍缩项``。
   对外 **返回标量**，可直接接入 ignite 的 ``create_supervised_trainer`` / ``Loss``；
   各分项通过 ``forward_components()`` / ``last_components()`` 获取，供训练日志使用。

3. ``LogMAE``：log 空间 MAE 指标（跨数量级物理量的推荐评估口径），
   可直接用 ``ignite.metrics.Loss(LogMAE())`` 包成指标。

.. warning::
   **关于 ``normalize_mse``（重要，已被对照实验证伪）**

   早先的建议是"用目标方差归一化 MSE，让两项损失数值可比"。**受控 A/B 实验
   （同数据、同 seed、同架构，只改损失）证明这个做法有害**：

   ======================  =========  ======  =====
   配置                     std比      斜率     R²
   ======================  =========  ======  =====
   纯 MSE                   1.231      0.173   -1.184
   +Recall λ=0.1（不归一化）  0.977      0.159   -0.651
   +Recall λ=0.1 normalize   0.194      0.094   -0.119
   +Recall λ=1.0 normalize   0.086      0.029   -0.366
   ======================  =========  ======  =====

   把 MSE 除以目标方差（本数据集 ≈4000）会**同时**削弱回归梯度三个数量级，
   而排序项是尺度不变的，于是优化被"只学排序、不学尺度"的解占据 ——
   预测值坍缩成一条窄带。**默认请保持 ``normalize_mse=False``。**
   若希望两项量级可比，正确做法是标准化**目标**（而不是归一化损失），
   见 ``TrainingConfig.log_target``。
"""

from typing import Dict, Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# 评估指标已迁移到 metrics.py，这里保留再导出以兼容旧调用
from metrics import (  # noqa: F401
    compute_recall_at_k,
    evaluate_loader_metrics,
    evaluate_recall_at_k,
    format_recall,
    recall_metric_name,
)


# ---------------------------------------------------------------------------
# 1. 可微的 Recall@K 代理损失
# ---------------------------------------------------------------------------
class RecallAtKLoss(nn.Module):
    """可微的 Recall@K 代理损失（单 batch 内的 listwise 排序损失）。

    Args:
        k_ratio: batch 内视为"正样本"的比例，即真实值最高的前 K%（默认 0.1）。
            正样本个数 ``K = ceil(batch_size * k_ratio)``，与评估指标口径一致。
        tau: softmax 温度。越小越"尖锐"（梯度更集中），越大越平滑。
        eps: 标准化时的数值保护项。

    说明：
        * batch 内正样本用 ``torch.topk(target)`` 在 ``no_grad`` 下选取
          （target 是常数，不需要梯度），梯度全部来自 ``pred``；
        * 损失对 ``pred`` 的**整体仿射变换不变**（只关心 batch 内次序），
          因此它**不会**惩罚、也**不能修复**预测值的尺度坍缩 ——
          尺度问题要靠 ``log_target`` / ``lambda_var`` / 关闭 ``normalize_mse`` 解决；
        * batch_size < 2 或 K 取到全部样本时没有排序信号，返回 0（保留计算图）。
    """

    def __init__(self, k_ratio: float = 0.1, tau: float = 1.0, eps: float = 1e-8):
        super().__init__()
        if not (0.0 < float(k_ratio) <= 1.0):
            raise ValueError(f"k_ratio 需在 (0, 1] 区间内，当前为 {k_ratio}")
        if float(tau) <= 0:
            raise ValueError(f"tau 必须为正数，当前为 {tau}")
        self.k_ratio = float(k_ratio)
        self.tau = float(tau)
        self.eps = float(eps)

    def num_positives(self, batch_size: int) -> int:
        """batch 内正样本个数 K（与评估指标一致，向上取整）。"""
        k = int(math.ceil(batch_size * self.k_ratio))
        return max(1, min(k, batch_size - 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1).float()
        target = target.reshape(-1).float()
        b = pred.numel()
        if b < 2:
            # batch 太小，没有排序信号；返回 0 但保留计算图
            return pred.sum() * 0.0

        k = self.num_positives(b)
        with torch.no_grad():
            _, topk_idx = torch.topk(target, k, largest=True)
            mask = torch.zeros(b, dtype=torch.bool, device=pred.device)
            mask[topk_idx] = True

        z = (pred - pred.mean()) / (pred.std(unbiased=False) + self.eps)
        z = z / self.tau

        pos_lse = torch.logsumexp(z[mask], dim=0)
        all_lse = torch.logsumexp(z, dim=0)
        return -pos_lse + all_lse


# ---------------------------------------------------------------------------
# 2. 防坍缩（尺度保持）项
# ---------------------------------------------------------------------------
class ScalePreservingTerm(nn.Module):
    """惩罚"预测值标准差 / 真实值标准差"偏离 1，直接对抗方差坍缩。

    ``term = (std(pred) / std(target) - 1)²``（target 统计量 detach）。
    可微、无新超参方向，适合与 MSE / Recall 损失相加。
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1).float()
        target = target.reshape(-1).float()
        if pred.numel() < 2:
            return pred.sum() * 0.0
        p_std = pred.std(unbiased=False)
        y_std = target.std(unbiased=False).detach()
        ratio = p_std / (y_std + self.eps)
        return (ratio - 1.0) ** 2


# ---------------------------------------------------------------------------
# 3. 组合损失：MSE + λ_recall × Recall@K + λ_var × 防坍缩
# ---------------------------------------------------------------------------
class CombinedLoss(nn.Module):
    """``MSE + λ_recall × Recall@K + λ_var × (std比-1)²``。

    ``forward`` **返回标量**（总损失），可直接交给 ignite 使用；分项请用
    ``forward_components()`` 或 ``last_components()``。

    Args:
        base_criterion: 基础回归损失（默认 ``nn.MSELoss()``）。融合模型可传入
            ``models.fusionmodel.FusionLoss`` 以复用其形状自适应逻辑。
        k_ratio: Recall@K 的正样本比例，默认 0.1。
        tau: 召回损失的 softmax 温度，默认 1.0。
        lambda_recall: 召回项权重，默认 0.1。设为 0 即退化为"纯 MSE + 防坍缩"。
        normalize_mse: **不建议开启**（见模块 docstring 的 A/B 实验结果）。
        lambda_var: 防坍缩项权重，默认 0.0（关闭）。建议从 0.1 ~ 1.0 试。
    """

    def __init__(
        self,
        base_criterion: Optional[nn.Module] = None,
        k_ratio: float = 0.1,
        tau: float = 1.0,
        lambda_recall: float = 0.1,
        normalize_mse: bool = False,
        lambda_var: float = 0.0,
    ):
        super().__init__()
        self.base_criterion = base_criterion if base_criterion is not None else nn.MSELoss()
        self.recall_loss = RecallAtKLoss(k_ratio=k_ratio, tau=tau)
        self.var_term = ScalePreservingTerm()
        self.lambda_recall = float(lambda_recall)
        self.lambda_var = float(lambda_var)
        self.normalize_mse = bool(normalize_mse)

        # 最近一次 forward 的分项（float，方便日志/调试）
        self.last_total: float = float("nan")
        self.last_mse: float = float("nan")
        self.last_recall: float = float("nan")
        self.last_var: float = float("nan")

    # -- 供训练循环使用：返回 (total, mse, recall) -------------------------
    def forward_components(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 ``(total, mse, recall)``；``var`` 项通过 ``last_components()`` 读取。

        注意：``mse`` 始终是**未归一化**的原始 MSE（便于日志与论文对比），
        归一化只作用于流入 ``total`` 的那一项。
        """
        mse = self.base_criterion(pred, target)
        if not torch.is_tensor(mse):
            mse = torch.as_tensor(mse, dtype=torch.float32)

        recall = self.recall_loss(pred, target)
        var = self.var_term(pred, target)

        mse_term = mse
        if self.normalize_mse:
            var_y = target.reshape(-1).float().var(unbiased=False).detach()
            mse_term = mse / (var_y + 1e-8)

        total = mse_term + self.lambda_recall * recall + self.lambda_var * var

        with torch.no_grad():
            self.last_total = float(total.detach())
            self.last_mse = float(mse.detach())
            self.last_recall = float(recall.detach())
            self.last_var = float(var.detach())
        return total, mse, recall

    # -- ignite / Loss 度量要求 criterion 返回标量 -------------------------
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total, _, _ = self.forward_components(pred, target)
        return total

    def last_components(self) -> Dict[str, float]:
        """最近一次 forward 的分项数值（供训练日志使用）。"""
        return {
            "loss_total": self.last_total,
            "loss_mse": self.last_mse,
            "loss_recall": self.last_recall,
            "loss_var": self.last_var,
        }

    def extra_repr(self) -> str:
        return (
            f"k_ratio={self.recall_loss.k_ratio}, tau={self.recall_loss.tau}, "
            f"lambda_recall={self.lambda_recall}, lambda_var={self.lambda_var}, "
            f"normalize_mse={self.normalize_mse}"
        )


# ---------------------------------------------------------------------------
# 4. log 空间 MAE 指标（可包成 ignite Loss 度量）
# ---------------------------------------------------------------------------
class LogMAE(nn.Module):
    """``mean |log1p(pred) - log1p(target)|``（预测为负时截断到 0）。

    Args:
        already_log: 若标签已经过 ``log1p`` 变换（``log_target=True``），
            则本指标退化为普通 MAE（此时 MAE 本身就等价于 log 空间误差）。
    """

    def __init__(self, already_log: bool = False):
        super().__init__()
        self.already_log = bool(already_log)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1).float()
        target = target.reshape(-1).float()
        if self.already_log:
            return torch.mean(torch.abs(pred - target))
        p = torch.log1p(torch.clamp(pred, min=0.0))
        t = torch.log1p(torch.clamp(target, min=0.0))
        return torch.mean(torch.abs(p - t))


# ---------------------------------------------------------------------------
# 5. 自测：python losses.py
# ---------------------------------------------------------------------------
class AuxTaskLoss(nn.Module):
    """④ 多任务辅助损失包装器：在基础损失上叠加"电子特征重建"项。

    模型侧通过 side-channel（``net.last_aux = (aux_pred, aux_target)``）暴露辅助任务的
    预测与目标，因此**不需要修改 ignite 的 process_function / 数据管道**。

    ``L = L_base + λ_aux · MSE(aux_pred, aux_target)``
    """

    def __init__(self, base_criterion: nn.Module, net: nn.Module,
                 lambda_aux: float = 0.1, attr: str = "last_aux"):
        super().__init__()
        self.base_criterion = base_criterion
        self.net = net
        self.lambda_aux = float(lambda_aux)
        self.attr = attr

    def forward(self, y_pred, y):
        loss = self.base_criterion(y_pred, y)
        aux = getattr(self.net, self.attr, None)
        if aux is not None and aux[0] is not None and aux[1] is not None:
            ap, at = aux
            loss = loss + self.lambda_aux * F.mse_loss(ap, at.to(ap.dtype).detach())
        return loss

    # 与 CombinedLoss 保持相同的日志接口
    def forward_components(self):
        return getattr(self.base_criterion, "forward_components", lambda: {})()

    def last_components(self):
        return getattr(self.base_criterion, "last_components", lambda: {})()


if __name__ == "__main__":
    torch.manual_seed(0)

    # --- 5.1 可导性检查 ---
    b = 32
    target = torch.rand(b) * 100.0
    pred = torch.randn(b, requires_grad=True)
    loss_fn = RecallAtKLoss(k_ratio=0.1, tau=1.0)
    loss = loss_fn(pred, target)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all(), "梯度异常"
    print(f"[1] RecallAtK 可导 OK: loss={loss.item():.4f}, K={loss_fn.num_positives(b)}")

    # --- 5.2 优化方向检查：把预测往真实顺序靠，损失应下降 ---
    pred_opt = torch.zeros(b, requires_grad=True)
    opt = torch.optim.Adam([pred_opt], lr=0.1)
    first = last = None
    for step in range(300):
        opt.zero_grad()
        l = loss_fn(pred_opt, target)
        l.backward()
        opt.step()
        if step == 0:
            first = l.item()
        last = l.item()
    rec = compute_recall_at_k(target.numpy(), pred_opt.detach().numpy(), (0.1,))
    print(f"[2] 优化后 loss: {first:.4f} -> {last:.4f}, {rec}")
    assert last < first, "召回损失没有下降，优化方向可能有误"

    # --- 5.3 CombinedLoss：返回标量 / 分项可读 / 防坍缩项有效 ---
    comb = CombinedLoss(k_ratio=0.1, tau=1.0, lambda_recall=0.1, lambda_var=0.5)
    pred2 = torch.randn(b, requires_grad=True)
    total = comb(pred2, target)
    assert total.dim() == 0, "CombinedLoss.forward 必须返回标量（ignite 兼容）"
    total.backward()
    print(f"[3] CombinedLoss 分项: {comb.last_components()}")
    assert comb.last_var > 0, "防坍缩项应大于 0"

    # 防坍缩项对"被压缩的预测"惩罚应更大
    shrunk = torch.full_like(target, float(target.mean()))
    wide = target + torch.randn(b) * target.std()
    assert comb.var_term(shrunk, target) > comb.var_term(wide, target), \
        "防坍缩项对压缩预测的惩罚应更大"
    print(f"[3] 防坍缩项: 压缩预测={float(comb.var_term(shrunk, target)):.4f} "
          f"> 正常预测={float(comb.var_term(wide, target)):.4f} OK")

    # --- 5.4 LogMAE ---
    y = torch.tensor([1.0, 10.0, 100.0])
    p = torch.tensor([2.0, 10.0, 200.0])
    print(f"[4] LogMAE 示例: {float(LogMAE()(p, y)):.4f} "
          f"(普通 MAE={float(torch.mean(torch.abs(p - y))):.4f})")

    # --- 5.5 评估工具兼容性（来自 metrics.py）---
    r = compute_recall_at_k([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], (0.2,))
    print(f"[5] compute_recall_at_k 兼容导出 OK: {r}")
    print("\nlosses.py 全部自测通过 ✅")
