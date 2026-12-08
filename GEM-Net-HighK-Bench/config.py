"""Pydantic model for default configuration and validation."""
"""Implementation based on the template of ALIGNN."""

import subprocess
from typing import Optional, Union,List
import os
from pydantic import root_validator

# vfrom pydantic import Field, root_validator, validator
from pydantic.typing import Literal
from utils import BaseSettings
from models.pyg_att import MatformerConfig
from pydantic import BaseSettings, root_validator
from typing import Union, Optional
from models.electronic_encoder import ElectronicEncoderConfig
from models.pyg_att import MatformerConfig
# from typing import List
# 新增：初始化logger
import logging  # 新增：导入logging模块
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # 设置日志级别

VERSION = "NA"

'''try:
    VERSION = (
        subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    )
except Exception as exp:
    VERSION = "NA"
    pass'''


FEATURESET_SIZE = {"basic": 11, "atomic_number": 1, "cfid": 438, "cgcnn": 92}


TARGET_ENUM = Literal[
    "target",
]

class FusionModelConfig(BaseSettings):
    name: str = "fusion_model"
    matformer_config: MatformerConfig = MatformerConfig(name="matformer")
    electronic_config: ElectronicEncoderConfig = ElectronicEncoderConfig()
    output_features: int = 1
    fusion_method: Literal["concat", "add", "attention"] = "concat"
    fusion_dim: int = 256
    fusion_heads: int = 8  # 交叉注意力头数（论文 4.2.2 描述为 8 头）
    # ---- 方法级新增：物理先验基线残差学习 + 电子语境注入消息传递 ----
    physics_baseline: bool = True  # Penn 模型 + BEC 构造 log 空间物理基线，网络学对数残差
    physics_prior_log_eps: float = 2.7  # 物理基线偏置初值 ≈ log1p(介电常数中位数)
    physics_features_dim: int = 3  # 物理基线特征维度：-2lnEg / ln(1+mean tr²) / ln(1+Σtr²/V)
    elec_injection: bool = True  # 电子逐原子表征 → 节点偏置注入周期性图注意力消息传递
    aux_task: bool = False  # ④ 多任务辅助：从融合表征重建电子特征向量（跨模态对齐）
    aux_dim: int = 8  # 辅助任务输出维度（= 电子特征维度）
    log_target: bool = False  # 由 train.py 按训练配置传入（物理基线仅在 log 空间启用）

    electronic_features_to_use: Optional[List[str]] = None  # 显式声明该参数
    # 新增：支持通过参数直接设置电子特征列表（简化配置传递）
    @root_validator(pre=True)
    def set_electronic_features(cls, values):
        """确保electronic_features_to_use正确覆盖到electronic_config中"""
        # 如果用户传入了electronic_features_to_use，优先使用
        if "electronic_features_to_use" in values and values["electronic_features_to_use"] is not None:
            # 初始化electronic_config（如果未定义）
            if "electronic_config" not in values:
                values["electronic_config"] = ElectronicEncoderConfig()
            # 直接赋值用户选择的特征列表（不使用默认值覆盖）
            values["electronic_config"].features_to_use = values["electronic_features_to_use"]
        return values



class TrainingConfig(BaseSettings):
    """Training config defaults and validation."""

    version: str = VERSION

    # dataset configuration
    dataset: str = "data/highk_bench.json"
    target: TARGET_ENUM = "target"
    task: Literal["regression", "classification"] = "regression"
    link: Literal["identity", "log", "logit"] = "identity"

    atom_features: Literal["basic", "atomic_number", "cfid", "cgcnn"] = "cgcnn"
    neighbor_strategy: Literal["k-nearest", "voronoi", "pairwise-k-nearest"] = "k-nearest"
    id_tag: str = "jid"

    # training configuration
    random_seed: Optional[int] = 123
    classification_threshold: Optional[float] = None
    n_val: Optional[int] = None
    n_test: Optional[int] = None
    n_train: Optional[int] = None
    train_ratio: Optional[float] = 0.8
    val_ratio: Optional[float] = 0.1
    test_ratio: Optional[float] = 0.1
    target_multiplication_factor: Optional[float] = None
    epochs: int = 100
    batch_size: int = 64
    weight_decay: float = 1e-5  # 与 train_props.py 保持一致（启用正则化）
    learning_rate: float = 0.01  # 与 train_props.py 保持一致（注意：对于融合模型，可能需要调小到 0.001）
    filename: str = "sample"
    warmup_steps: int = 2000
    criterion: Literal["mse", "l1", "poisson", "zig", "combined_recall"] = "mse"
    # ---- Recall@K 组合损失超参数（仅当 criterion == "combined_recall" 时生效）----
    k_ratio: float = 0.1  # batch 内视为正样本的比例（真实值最高的前 K%）
    tau: float = 1.0  # 召回损失的 softmax 温度
    lambda_recall: float = 0.1  # 召回项权重 λ：total = MSE + λ × Recall@K
    normalize_mse: bool = False  # True 时用目标方差归一化 MSE，使两项量级可比
    recall_k_values: List[float] = [0.1, 0.2, 0.3]  # 评估时报告的 Recall@K
    # eval_recall_at_k: None=自动（criterion="combined_recall" 时开启）；
    #                   False=强制关闭（不跑任何额外验证，速度最快）；
    #                   True=强制开启（复用 evaluator 缓存，几乎零额外开销）
    eval_recall_at_k: Optional[bool] = None
    recall_eval_every: int = 1  # 每 N 个 epoch 评估一次 Recall@K（1=每个 epoch）
    lambda_var: float = 0.0  # 防坍缩正则权重 λ_var × (std(pred)/std(y) − 1)²
    # ---- 电子特征 padding 处理口径（修复“池化能量 89.9% 来自 padding”的缺陷）----
    #   "masked"（推荐）：只用真实原子统计全局 mean/std，标准化后把 padding 置零，
    #                     并把掩码传给编码器（注意力屏蔽 + 掩码均值池化）；
    #   "legacy"        ：旧行为——按原子位置统计，padding 被标准化成非零常数，污染池化
    electronic_norm: Literal["masked", "legacy"] = "masked"
    prediction_min: Optional[float] = None  # 预测值下界（如 0.0；None=不裁剪）
    prediction_max: Optional[float] = None  # 预测值上界（如 1200；None=不裁剪）
    # ---- 训练稳定性（防止 log 空间输出在少数样本上爆炸）----
    grad_clip_norm: Optional[float] = None  # 梯度裁剪 max_norm（建议 1.0；None=关闭）
    use_best_checkpoint_for_test: bool = False  # 用"最优 checkpoint"而非最后 epoch 出测试结果
    # ---- 高值区加权采样（让每个 epoch 更频繁抽到高介电常数样本）----
    high_value_sampling: bool = False
    high_value_threshold: float = 50.0  # 真实值高于该阈值的样本被加权
    high_value_weight: float = 3.0  # 加权倍数
    # ---- 目标变换（⑤ 同方差化）：log1p 或 Box-Cox（λ 在训练集上自动拟合）----
    target_transform: Literal["none", "log1p", "boxcox"] = "none"
    boxcox_lambda: Optional[float] = None  # None=自动拟合（写入 output_dir/boxcox_lambda.json）
    # ---- 损失形态：MSE 会去追极端样本，Huber 可抑制"低值被预测成高值"的跑飞 ----
    base_loss: Literal["mse", "huber"] = "mse"
    huber_delta: float = 0.3  # log/变换空间 Huber 的 δ（0.3 ≈ 1.35 倍误差）
    # ---- ④ 多任务辅助：从融合表征重建每样本电子特征向量（跨模态对齐）----
    aux_task: bool = False
    lambda_aux: float = 0.1
    # ---- ③ 两阶段：主训练结束后冻结编码器、只微调预测头 ----
    head_finetune_epochs: int = 0
    head_finetune_lr: float = 2e-4
    # ---- 调度器 ----
    pct_start: float = 0.3  # OneCycle 预热比例（150 epoch 下 0.3≈45 epoch，偏长）
    div_factor: float = 25.0  # OneCycle 初始学习率 = max_lr / div_factor
    final_div_factor: float = 1e4  # OneCycle 末端学习率 = max_lr / final_div_factor
    # ---- 目标变换（解决"预测值被压缩/方差坍缩"的关键开关）----
    log_target: bool = False  # True: 标签先做 log1p 变换再训练（跨数量级目标推荐）
    checkpoint_metric: str = "neg_mae"  # 早停/最优权重使用的指标（需是"越大越好"的名字）
    optimizer: Literal["adamw", "sgd"] = "adamw"
    scheduler: Literal["onecycle", "none", "step", "cosine"] = "onecycle"
    pin_memory: bool = False
    save_dataloader: bool = True
    write_checkpoint: bool = True
    write_predictions: bool = True
    store_outputs: bool = True
    progress: bool = True
    log_tensorboard: bool = False
    standard_scalar_and_pca: bool = False
    use_canonize: bool = True
    num_workers: int = 10  # 与 train_props.py 保持一致（注意：my_dataset 会覆盖为 0）
    cutoff: float = 8.0
    max_neighbors: int = 12
    keep_data_order: bool = False
    distributed: bool = False
    n_early_stopping: Optional[int] = None
    output_dir: str = os.path.abspath(".")
    matrix_input: bool = False
    pyg_input: bool = False
    use_lattice: bool = False
    use_angle: bool = False

    # model configuration
    model: Union[MatformerConfig, FusionModelConfig] = FusionModelConfig()  # 默认使用融合模型

    @root_validator()
    def set_input_sizes(cls, values):
        """自动配置模型输入维度（关键：同步电子特征配置）"""
        # 1. 原子特征维度配置（保留原有逻辑）
        atom_feat_size = FEATURESET_SIZE[values["atom_features"]]
        if isinstance(values["model"], FusionModelConfig):
            values["model"].matformer_config.atom_input_features = atom_feat_size
        else:
            values["model"].atom_input_features = atom_feat_size

        # 2. 核心修改：同步电子编码器配置（确保与用户选择的特征一致）
        if isinstance(values["model"], FusionModelConfig):
            ele_config = values["model"].electronic_config
            # 确保max_atoms与数据处理一致（与data.py中的max_atoms同步）
            ele_config.max_atoms = 31  # 需与electronic_processor.py中的max_atoms保持一致
            
            # 处理特征列表为None的情况（设置默认值）
            if ele_config.features_to_use is None:
                ele_config.features_to_use = ["fermi", "Born effective charges", "elastic_tensor", "band_gap"]
                logger.warning("未指定电子特征，使用默认特征列表")
            
            # 动态计算电子特征输入维度（增加日志透明度）
            bec_dim = 4 if "Born effective charges" in ele_config.features_to_use else 0
            elastic_dim = 2 if "elastic_tensor" in ele_config.features_to_use else 0
            band_gap_dim = 1 if "band_gap" in ele_config.features_to_use else 0
            fermi_dim = 1 if "fermi" in ele_config.features_to_use else 0
            
            # 打印各特征维度贡献（方便调试）
            logger.debug(f"特征维度明细: BEC={bec_dim}, 弹性张量={elastic_dim}, 带隙={band_gap_dim}, 费米能级={fermi_dim}")
            
            total_input_dim = bec_dim + elastic_dim + band_gap_dim + fermi_dim
            # 防护：避免总维度为0
            if total_input_dim == 0 and os.environ.get("ALLOW_ZERO_FEATURES") != "1":
                raise ValueError("电子特征总维度为0，请至少选择一种有效特征")
            
            ele_config.input_dim = total_input_dim  # 动态设置输入维度
            
            # 确保电子编码器输出维度与结构编码器匹配（融合需要）
            ele_config.output_dim = values["model"].matformer_config.fc_features
            
            # 打印最终生效的电子特征及维度（用于验证）
            logger.info(f"最终生效的电子特征: {ele_config.features_to_use}")
            logger.info(f"电子特征输入维度: {ele_config.input_dim}")  # 验证维度是否正确
            
            # 校验特征合法性（与electronic_processor.py保持一致）
            valid_features = {"fermi", "Born effective charges", "elastic_tensor", "band_gap"}
            invalid = [f for f in ele_config.features_to_use if f not in valid_features]
            if invalid:
                raise ValueError(f"无效电子特征: {invalid}，可选特征: {valid_features}")

        # 3. 分类任务适配（保留原有逻辑）
        if values["classification_threshold"] is not None:
            values["task"] = "classification"
            if isinstance(values["model"], FusionModelConfig):
                values["model"].output_features = 2
            else:
                values["model"].output_features = 2

        return values

    @root_validator()
    def check_target_transform_settings(cls, values):
        """校验目标变换/损失开关的合法性（避免静默产生错误的预测值）。"""
        # 0) target_transform 是目标变换的"新口径"，log_target 是历史开关；
        #    只要指定了 target_transform，就同步把 log_target 置 True
        #    （整个训练/评估管线用 log_target 表示"处于变换空间"）。
        tt = str(values.get("target_transform", "none") or "none")
        if tt != "none":
            values["log_target"] = True
        log_target = values.get("log_target", False)
        link = values.get("link", "identity")
        # 1) 模型内部的 link 已经会对输出取 exp（Matformer / FusionModel 都会），
        #    因此 log_target 与 link="log" 同时开启会导致重复变换，必须禁止。
        if log_target and link == "log":
            raise ValueError(
                "log_target=True 与 link='log' 不能同时使用：模型的 link 已对输出做 exp，"
                "再叠加 log1p 目标变换会得到错误结果。log_target 应搭配 link='identity'。"
            )
        # 2) log_target 只对回归任务有意义
        if log_target and values.get("classification_threshold") is not None:
            raise ValueError("log_target 仅适用于回归任务，不能与 classification_threshold 同时使用")
        # 3) normalize_mse 已被 A/B 实验证明会导致预测值坍缩，这里给出显式警告
        if values.get("normalize_mse", False) and values.get("criterion") == "combined_recall":
            logger.warning(
                "normalize_mse=True 会把 MSE 除以目标方差，导致回归梯度被削弱约 3 个数量级，"
                "实测会让预测值标准差坍缩到真实值的 ~0.2 倍（对照实验：不归一化 0.98 vs "
                "归一化 0.19）。如非必要请保持 normalize_mse=False。"
            )
        return values
#性能提升，泛化性能，选择性