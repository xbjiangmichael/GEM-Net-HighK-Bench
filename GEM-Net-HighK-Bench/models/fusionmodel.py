import torch
import torch.nn as nn
from torch import Tensor
from pydantic.typing import Literal
from utils import BaseSettings
from models.pyg_att import Matformer, MatformerConfig
from models.electronic_encoder import ElectronicEncoder, ElectronicEncoderConfig
import logging  # 新增：引入日志模块


logger = logging.getLogger(__name__)

# ---------------------------
# 1. 融合模型配置（含预测模块参数）
# ---------------------------
class FusionModelConfig(BaseSettings):
    """融合模型配置（包含预测模块参数）"""
    name: Literal["fusion_model"] = "fusion_model"
    # 子模型配置
    matformer_config: MatformerConfig = MatformerConfig(name="matformer")
    electronic_config: ElectronicEncoderConfig = ElectronicEncoderConfig()
    # 融合参数
    fusion_method: Literal["concat", "add", "attention"] = "concat"
    fusion_dim: int = 256  # 融合后特征维度
    fusion_heads: int = 8  # 交叉注意力的头数（对应论文 4.2.2 的 8 个注意力头）
    # 预测模块参数
    task: Literal["regression", "classification"] = "regression"  # 任务类型
    output_features: int = 1  # 输出维度（分类时为类别数）
    link: Literal["identity", "log", "logit"] = "identity"  # 回归链接函数
    fc_layers: int = 2  # 预测头全连接层数
    dropout_rate: float = 0.1
    # ---- 方法级新增：物理先验基线残差学习 + 电子语境注入消息传递 ----
    # physics_baseline: 用 Penn 模型(ε∝Eg^-2)与 BEC 离子极化驱动力构造 log 空间物理基线，
    #                   网络只学习"对数残差"，把电子物理先验作为显式约束。
    # elec_injection:   把电子编码器的逐原子输出投影为节点级偏置，注入周期性图注意力的
    #                   消息传递过程（对应论文 4.2.2 "作为显式物理约束注入消息传递过程"）。
    physics_baseline: bool = True
    physics_prior_log_eps: float = 2.7  # 物理基线偏置初值 ≈ log1p(JARVIS-ECP 介电常数中位数 14.4)
    physics_features_dim: int = 3  # -2lnEg / ln(1+mean tr²) / ln(1+Σtr²/V)
    elec_injection: bool = True
    log_target: bool = False  # 是否在 log1p 空间训练（物理基线仅在 log 空间下启用）
    # ---- ④ 多任务辅助：从融合表征重建每样本的电子特征向量（跨模态对齐）----
    aux_task: bool = False
    aux_dim: int = 8

    class Config:
        env_prefix = "fusion_model"


# ---------------------------
# 2. 融合模型（含预测模块）
# ---------------------------
class FusionModel(nn.Module):
    """融合模型 + 预测模块"""
    def __init__(self, config: FusionModelConfig = FusionModelConfig()):
        super().__init__()
        self.config = config
        self.electronic_config = config.electronic_config
        logger.info(f"模型使用的电子特征配置: {self.electronic_config.features_to_use}")

        
        self.task = config.task

        # 1. 子模型（结构特征 + 电子特征）
        self.matformer = Matformer(config.matformer_config)
        self.electronic_encoder = ElectronicEncoder(config.electronic_config)

        # 2. 特征融合层
        self.fusion_method = config.fusion_method
        self.mat_dim = config.matformer_config.fc_features  # Matformer输出维度
        self.ele_dim = config.electronic_config.output_dim   # 电子编码器输出维度
        self.dropout = nn.Dropout(config.dropout_rate)  # 新增：dropout层

        # 新增：验证融合维度合法性
        if self.fusion_method == "add" and self.mat_dim != self.ele_dim and config.fusion_dim != self.mat_dim and config.fusion_dim != self.ele_dim:
            logger.warning(f"add融合方式下，子模型维度({self.mat_dim}, {self.ele_dim})与融合维度({config.fusion_dim})不匹配，可能影响性能")

        if self.fusion_method == "concat":
            self.fusion_layer = nn.Sequential(  # 修改：增加激活和归一化
                nn.Linear(self.mat_dim + self.ele_dim, config.fusion_dim),
                nn.SiLU(),
                nn.BatchNorm1d(config.fusion_dim)
            )
        elif self.fusion_method == "add":
            self.mat_proj = nn.Linear(self.mat_dim, config.fusion_dim)
            self.ele_proj = nn.Linear(self.ele_dim, config.fusion_dim)
            self.fusion_layer = nn.Sequential(  # 修改：增加激活和归一化
                nn.SiLU(),
                nn.BatchNorm1d(config.fusion_dim)
            )
        elif self.fusion_method == "attention":
            # ---- 真正的交叉注意力融合（对应论文 4.2.2）----
            #   Query    = 几何编码器输出的晶体级表征（1 个 token）
            #   Key/Value= 电子编码器的【逐原子】表征（max_atoms 个 token，padding 被屏蔽）
            # 说明：原实现是一个逐样本标量门控（且输出维度与预测头不匹配、一旦启用就报错），
            #       这里替换为多头缩放点积注意力，输出维度对齐 config.fusion_dim。
            heads = int(getattr(config, "fusion_heads", 8))
            while heads > 1 and (self.mat_dim % heads) != 0:
                heads -= 1
            self.fusion_heads = heads
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=self.mat_dim, num_heads=heads, batch_first=True
            )
            self.elec_kv_proj = (
                nn.Linear(self.ele_dim, self.mat_dim)
                if self.ele_dim != self.mat_dim
                else nn.Identity()
            )
            self.attn_norm = nn.LayerNorm(self.mat_dim)
            self.fusion_layer = nn.Sequential(
                nn.Linear(2 * self.mat_dim, config.fusion_dim),
                nn.SiLU(),
                nn.BatchNorm1d(config.fusion_dim),
            )
            self.fusion_dim = config.fusion_dim

        

        # 3. 预测模块（全连接头）
        self.fc_head = self._build_fc_head(
            input_dim=config.fusion_dim,
            output_dim=config.output_features,
            num_layers=config.fc_layers
        )

        # 5. 新增：物理先验基线（log 空间残差学习）
        #    物理动机：Penn 模型给出电子极化 ε_elec ∝ Eg^-2；离子极化贡献 ∝ Σ(Z*)^2。
        #    这里用两个物理量构造线性基线 log ε0 = w1·(-2 ln Eg) + w2·ln(1+mean(trace²)) + b，
        #    网络头只负责学习"对数残差" log ε − log ε0。
        self.physics_baseline = bool(getattr(config, "physics_baseline", True))
        self.elec_injection = bool(getattr(config, "elec_injection", True))
        self.mat_node_dim = config.matformer_config.node_features

        if self.physics_baseline:
            n_phys = int(getattr(config, "physics_features_dim", 3))
            self.physics_head = nn.Linear(n_phys, 1)
            nn.init.xavier_uniform_(self.physics_head.weight, gain=0.5)
            with torch.no_grad():
                self.physics_head.bias.fill_(float(getattr(config, "physics_prior_log_eps", 2.7)))
            # 物理基线的可学习强度：用 tanh 有界到 (−1, 1)，避免基线被无限放大
            # （此前是无界参数，是 log 空间输出"爆炸"的来源之一）
            self.physics_scale_raw = nn.Parameter(torch.tensor(1.0))
        else:
            self.physics_head = None

        # 6. 新增：电子语境注入消息传递
        #    把电子编码器的【逐原子】输出（不再是池化后的全局向量）投影为节点级偏置，
        #    在进入 Matformer 的周期性图注意力堆栈前加到节点表征上，随 5 层消息传递传播。
        if self.elec_injection:
            self.elec_node_proj = nn.Sequential(
                nn.Linear(self.ele_dim, self.mat_node_dim),
                nn.LayerNorm(self.mat_node_dim),
            )
            # 注入强度（初始较小，训练中自适应；也便于消融时观察其增长）
            self.elec_bias_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.elec_node_proj = None

        # 4. 任务相关函数（链接函数/激活函数）
        self.link = self._get_link_function(config.link)
        if self.task == "classification":
            self.softmax = nn.LogSoftmax(dim=1)

        # 7. 新增：④ 多任务辅助头（从融合表征重建电子特征向量 -> 跨模态对齐）
        #    预测目标 = 该样本电子特征的掩码均值（已标准化，均值 0 方差 1），
        #    因此等价于一个"从结构+电子联合表征反推电子语境"的辅助回归任务。
        self.aux_task = bool(getattr(config, "aux_task", False))
        self.last_aux = None  # side-channel：供 AuxTaskLoss 读取
        if self.aux_task:
            self.aux_head = nn.Linear(config.fusion_dim, int(getattr(config, "aux_dim", 8)))
        else:
            self.aux_head = None

    @staticmethod
    def _aux_target(data, device):
        """辅助任务目标：每样本电子特征的掩码均值 [B, d]。"""
        x = getattr(data, "electronic_features", None)
        if x is None:
            return None
        x = x.to(device).float()
        mask = getattr(data, "electronic_mask", None)
        if mask is None:
            return x.mean(dim=1)
        mask = mask.to(device).float()
        if mask.dim() == 1:
            mask = mask.view(x.shape[0], -1)
        w = mask.unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp(min=1.0)

    @staticmethod
    def _align_node_electronic(g, ele_nodes: Tensor, mask=None) -> Tensor:
        """把 [B, L, d] 的逐原子电子表征对齐到批量图的节点顺序，得到 [N, d]。

        对齐依据：PyG 批量图里节点的原子序号 = 全局节点序号 − 该样本的起始偏移 (ptr[batch])。
        超出 L 的原子（原子数 > max_atoms 的样本）与 padding 位置都置零。
        """
        n_nodes = g.x.shape[0]
        device = ele_nodes.device
        batch = getattr(g, "batch", None)
        if batch is None:
            batch = torch.zeros(n_nodes, dtype=torch.long, device=device)
        ptr = getattr(g, "ptr", None)
        start = ptr[batch] if ptr is not None else torch.zeros_like(batch)
        node_atom = torch.arange(n_nodes, device=device) - start
        L = ele_nodes.shape[1]
        valid = (node_atom < L).to(ele_nodes.dtype)
        idx = node_atom.clamp(min=0, max=L - 1)
        out = ele_nodes[batch, idx]
        if mask is not None:
            m = mask.to(device).float()
            out = out * m[batch, idx].unsqueeze(-1)
        return out * valid.unsqueeze(-1)

    def _physics_term(self, data, out: Tensor) -> Tensor:
        """物理基线项（仅在 log 空间训练时启用）。"""
        if self.physics_head is None or not bool(getattr(self.config, "log_target", False)):
            return torch.zeros((), device=out.device, dtype=out.dtype)
        ph = getattr(data, "physics_features", None)
        if ph is None:
            return torch.zeros((), device=out.device, dtype=out.dtype)
        ph = ph.to(out.device).float()
        # 维度兜底：若传入的物理特征维度与基线头不一致，按需截断/补零
        d_in = self.physics_head.in_features
        if ph.shape[-1] != d_in:
            if ph.shape[-1] > d_in:
                ph = ph[..., :d_in]
            else:
                pad = torch.zeros(*ph.shape[:-1], d_in - ph.shape[-1], device=ph.device,
                                  dtype=ph.dtype)
                ph = torch.cat([ph, pad], dim=-1)
        baseline = self.physics_head(ph).squeeze(-1)  # [B]
        baseline = baseline * torch.tanh(self.physics_scale_raw)  # 强度有界到 (−1, 1)
        # 输出幅度也加上界（±3 个对数单位 ≈ ±20 倍），防止少数样本上物理项跑飞
        baseline = torch.clamp(baseline, -3.0, 3.0)
        if out.dim() == 1:
            return baseline
        return baseline.view(-1, *([1] * (out.dim() - 1)))

    def _build_fc_head(self, input_dim: int, output_dim: int, num_layers: int) -> nn.Sequential:
        """构建预测头的全连接层（支持多层）"""
        layers = []
        current_dim = input_dim
        for _ in range(num_layers - 1):
            next_dim = current_dim // 2
            layers.extend([
                nn.Linear(current_dim, next_dim),
                nn.SiLU(),
                nn.BatchNorm1d(next_dim),
                nn.Dropout(self.config.dropout_rate)  # 使用配置中的dropout率
            ])
            current_dim = next_dim
        layers.append(nn.Linear(current_dim, output_dim))
        return nn.Sequential(*layers)

    def _get_link_function(self, link_name: str):
        """获取回归任务的链接函数"""
        if link_name == "identity":
            return lambda x: x
        elif link_name == "log":
            return lambda x: torch.exp(x.clamp(max=20))  # 新增：防止指数爆炸
        elif link_name == "logit":
            return torch.sigmoid
        else:
            raise ValueError(f"不支持的链接函数：{link_name}")

    def forward(self, data) -> Tensor:
        """前向传播：电子语境注入 -> 双通道特征提取 -> 交叉注意力融合 -> 物理基线 + 残差预测"""
        # 0. 电子语境注入消息传递：把【逐原子】电子表征投影为节点偏置
        ele_nodes = None
        node_bias = None
        if (self.elec_node_proj is not None) or (self.fusion_method == "attention"):
            ele_nodes = self.electronic_encoder(data, return_nodes=True)  # [B, L, d]
        if self.elec_node_proj is not None:
            g = data.structure_data[0]
            node_bias = self._align_node_electronic(
                g, ele_nodes, getattr(data, "electronic_mask", None)
            )
            node_bias = self.elec_node_proj(node_bias) * self.elec_bias_scale

        # 1. 子模型提取特征
        mat_feat = self.matformer(
            data.structure_data, return_feature=True, node_bias=node_bias
        )
        ele_feat = self.electronic_encoder(data, return_feature=True)

        #print("结构分支输出：", mat_feat.mean(), mat_feat.max())  # 检查是否有异常
        #print("电子分支输出：", ele_feat.mean(), ele_feat.max())


        logger.debug(f"结构特征形状: {mat_feat.shape}, 电子特征形状: {ele_feat.shape}")  # 新增

        # 新增：特征维度检查
        if mat_feat.shape[0] != ele_feat.shape[0]:
            raise ValueError(f"结构特征与电子特征批次大小不匹配：{mat_feat.shape[0]} vs {ele_feat.shape[0]}")

        # 2. 特征融合
        mat_feat = self.dropout(mat_feat)  # 应用dropout
        ele_feat = self.dropout(ele_feat)

        if self.fusion_method == "concat":
            fused_feat = torch.cat([mat_feat, ele_feat], dim=1)
            fused_feat = self.fusion_layer(fused_feat)
        elif self.fusion_method == "add":
            mat_proj = self.mat_proj(mat_feat)
            ele_proj = self.ele_proj(ele_feat)
            fused_feat = self.fusion_layer(mat_proj + ele_proj)
        elif self.fusion_method == "attention":
            # 交叉注意力：以几何表征为 Query，逐原子电子表征为 Key/Value
            if ele_nodes is None:
                ele_nodes = self.electronic_encoder(data, return_nodes=True)
            kv = self.elec_kv_proj(ele_nodes)  # [B, L, mat_dim]
            kv_mask = getattr(data, "electronic_mask", None)
            key_padding_mask = None
            if kv_mask is not None:
                key_padding_mask = kv_mask.to(kv.device).float() < 0.5
            q = mat_feat.unsqueeze(1)  # [B, 1, mat_dim]
            ctx, _ = self.cross_attn(
                q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False
            )
            ctx = self.attn_norm(ctx.squeeze(1))  # [B, mat_dim]
            fused_feat = self.fusion_layer(torch.cat([mat_feat, ctx], dim=-1))
        else:
            raise ValueError(f"不支持的融合方式：{self.fusion_method}")

        # ④ 多任务辅助：从融合表征重建电子特征向量（结果经 side-channel 交给 AuxTaskLoss）
        if self.aux_head is not None:
            self.last_aux = (
                self.aux_head(fused_feat),
                self._aux_target(data, fused_feat.device),
            )
        else:
            self.last_aux = None

        # 3. 预测模块输出结果（残差），再加上物理先验基线
        out = self.fc_head(fused_feat)
        if self.task == "regression":
            out = out + self._physics_term(data, out)

        # 4. 任务后处理
        if self.task == "regression" and self.link:
            out = self.link(out)
        elif self.task == "classification":
            out = self.softmax(out)

        return torch.squeeze(out)
        



# ---------------------------
# 3. 预测模块的损失函数（配套使用）
# ---------------------------
class FusionLoss(nn.Module):
    """融合模型的损失函数"""
    def __init__(self, task: str = "regression", reduction: str = "mean"):  # 新增：reduction参数
        super().__init__()
        self.task = task
        self.reduction = reduction
        if task == "regression":
            self.loss_fn = nn.MSELoss(reduction=reduction)
        elif task == "classification":
            self.loss_fn = nn.NLLLoss(reduction=reduction)
        else:
            raise ValueError(f"不支持的任务类型：{task}")

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        # 新增：目标值形状检查与自适应修正
        if self.task == "regression":
            # 兼容 [batch] vs [batch, 1] 的常见情况
            if pred.dim() == 1 and target.dim() == 2 and target.shape[1] == 1:
                target = target.squeeze(-1)  # [batch, 1] -> [batch]
            elif pred.dim() == 2 and pred.shape[1] == 1 and target.dim() == 1:
                pred = pred.squeeze(-1)      # [batch, 1] -> [batch]

            if pred.shape != target.shape:
                raise ValueError(
                    f"回归任务预测形状与目标形状不匹配：{pred.shape} vs {target.shape}"
                )

        return self.loss_fn(pred, target)

        
        #if pred.shape != target.shape:
        #    raise ValueError(f"预测形状与目标形状不匹配：{pred.shape} vs {target.shape}")
        #return self.loss_fn(pred, target)