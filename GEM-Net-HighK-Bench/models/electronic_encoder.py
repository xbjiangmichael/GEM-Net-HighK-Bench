import torch
import torch.nn as nn
from pydantic.typing import Literal
from utils import BaseSettings
from typing import List
import logging

# 配置 logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

class ElectronicEncoderConfig(BaseSettings): 
    """电子结构编码器配置（修正input_dim默认值）"""
    name: Literal["electronic_encoder"] = "electronic_encoder"
    input_dim: int = 8  # 关键修改：从2改为8（匹配8维原子特征）
    model_dim: int = 128  # 与Matformer node_features保持一致
    n_heads: int = 4  # 注意力头数（需满足model_dim % n_heads == 0）
    n_layers: int = 3  # Transformer层数
    max_atoms: int = 31  # 与data.py中原子数上限保持一致
    output_dim: int = 128  # 与Matformer fc_features匹配
    features_to_use: List[str] = ["fermi", "Born effective charges", "band_gap","elastic_tensor"]  # 新增特征选择配置


    class Config:
        env_prefix = "electronic_encoder"


class ElectronicEncoder(nn.Module):
    """电子结构编码器（增强输入维度校验）"""
    def __init__(self, config: ElectronicEncoderConfig = ElectronicEncoderConfig()):
        super().__init__()
        self.config = config

        # 输入投影：8维原子特征 → model_dim维
        self.input_proj = nn.Linear(config.input_dim, config.model_dim)
        # 位置编码：区分不同原子的位置（max_atoms个位置）
        self.pos_embedding = nn.Embedding(config.max_atoms, config.model_dim)
        # Transformer编码器层（batch_first=True适配[batch, seq_len, dim]输入）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.n_heads,
            batch_first=True,
            dim_feedforward=config.model_dim * 4,  # 前馈层维度（常规设为4倍model_dim）
            activation="gelu",
            norm_first=True  # 预归一化提升训练稳定性
        )
        # enable_nested_tensor=False：norm_first=True 时 PyTorch 会每次都发一条
        # "enable_nested_tensor is True, but ... norm_first was True" 的 UserWarning，
        # 这里显式关闭嵌套张量以保持日志干净（对结果无影响）。
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=config.n_layers, enable_nested_tensor=False
        )
        # 全局池化：原子级特征 → 晶体级特征
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        # 输出投影：model_dim → output_dim
        self.output_proj = nn.Linear(config.model_dim, config.output_dim)

    def forward(self, data, return_feature=False, return_nodes=False) -> torch.Tensor:
        """前向传播（增强维度校验）

        Args:
            return_nodes: True 时返回池化【之前】的逐原子表征 [B, L, output_dim]，
                供融合模型把它作为节点偏置注入几何分支的消息传递过程。
        """
        # 提取电子特征：[batch_size, max_atoms, 8]
        x = data.electronic_features

        if x.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"电子特征输入维度错误：最后一维应为{self.config.input_dim}，实际为{x.shape[-1]}\n"
                f"选择的特征: {self.config.features_to_use}"
            )


        if torch.isnan(x).any() or torch.isinf(x).any():
            raise ValueError(f"电子编码器输入含NaN/Inf，样本索引：{torch.where(torch.isnan(x))}")

        # 检查输入特征范围
        if x.numel() > 0 and (x.max() > 1e4 or x.min() < -1e4):
            logger.warning(
                f"电子编码器输入特征范围异常：max={x.max().item()}, min={x.min().item()}"
            )


        if x.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"电子特征输入维度错误：最后一维应为{self.config.input_dim}，实际为{x.shape[-1]}\n"
                f"请检查ElectronicFeatureProcessor的特征处理逻辑"
            )
        if len(x.shape) != 3:
            raise ValueError(
                f"电子特征应为3维张量[batch, max_atoms, input_dim]，实际为{x.shape}"
            )

        # 输入投影 + 位置编码
        batch_size, seq_len, _ = x.shape
        x = self.input_proj(x)  # [batch, max_atoms, model_dim]
        pos_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)  # [batch, max_atoms]
        x = x + self.pos_embedding(pos_ids)  # 加入位置信息

        # ---- 新增：读取 padding 掩码（1=真实原子，0=填充）----
        # 本数据集平均约 52% 的位置是 padding；若不屏蔽，池化能量约 90% 来自填充，
        # 编码器实际只学到“原子个数”而非电子结构。
        mask = getattr(data, "electronic_mask", None)
        if mask is not None:
            mask = mask.to(x.device).float()
            if mask.dim() == 1:
                mask = mask.view(batch_size, -1)
            if mask.shape[1] != seq_len:
                logger.warning(
                    f"电子特征掩码长度 {mask.shape[1]} 与序列长度 {seq_len} 不一致，已自动对齐"
                )
                if mask.shape[1] > seq_len:
                    mask = mask[:, :seq_len]
                else:
                    mask = torch.nn.functional.pad(mask, (0, seq_len - mask.shape[1]))
            mask = (mask > 0.5).float()
            # 兜底：某样本若全为 0（掩码异常），退化为“全部有效”，避免除零/全屏蔽
            empty = mask.sum(dim=1, keepdim=True) == 0
            if bool(empty.any()):
                mask = torch.where(empty, torch.ones_like(mask), mask)

        # Transformer编码（捕捉原子间电子关联）
        if mask is not None:
            # padding 位置作为 key 被屏蔽，不参与注意力计算
            x = self.transformer(x, src_key_padding_mask=(mask < 0.5))
        else:
            x = self.transformer(x)  # [batch, max_atoms, model_dim]

        # 新增：需要逐原子表征时（供"电子语境注入消息传递"使用），
        # 在池化前返回 [B, L, output_dim]；padding 位置已被掩码置零。
        if return_nodes:
            nodes = self.output_proj(x)  # [B, L, output_dim]
            if mask is not None:
                nodes = nodes * mask.unsqueeze(-1)
            return nodes

        # 全局池化（聚合所有原子的电子特征）
        if mask is not None:
            # 掩码均值池化：只在真实原子上取平均（修复 padding 稀释）
            w = mask.unsqueeze(-1)  # [B, L, 1]
            x = (x * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)  # [batch, model_dim]
        else:
            x = x.transpose(1, 2)  # [batch, model_dim, max_atoms]
            x = self.global_pool(x).squeeze(-1)  # [batch, model_dim]

        # 输出投影
        features = self.output_proj(x)  # [batch, output_dim]


        if torch.isnan(features).any() or torch.isinf(features).any():
            raise ValueError(f"电子编码器输出含NaN/Inf，可能是Transformer层计算溢出")

        if features.max() > 1e4 or features.min() < -1e4:
            logger.warning(
                f"电子编码器输出特征范围异常：max={features.max().item()}, min={features.min().item()}"
    )

        if return_feature:
            return features  # 返回晶体级电子特征（用于融合模型）
        else:
            # 若用于独立预测，可在此添加任务头（如回归/分类层）
            return features