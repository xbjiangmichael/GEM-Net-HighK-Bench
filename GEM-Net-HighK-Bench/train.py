from functools import partial

# ---- 关闭 cuBLAS 非确定性告警 ----
# ignite 的 DeterministicEngine（由 random_seed 触发）会调用
# torch.use_deterministic_algorithms(True, warn_only=True)，而 cuBLAS 矩阵乘在 CUDA>=10.2 上
# 需要显式指定确定性 workspace 才不会每步刷 UserWarning。必须在 import torch 之前设置。
import os as _os

_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# from pathlib import Path
from typing import Any, Dict, Union
from sklearn.metrics import roc_auc_score
import ignite
import torch

from ignite.contrib.handlers import TensorboardLogger
try:
    from ignite.contrib.handlers.stores import EpochOutputStore
except Exception as exp:
    from ignite.handlers.stores import EpochOutputStore

    pass
from ignite.handlers import EarlyStopping
from ignite.contrib.handlers.tensorboard_logger import (
    global_step_from_engine,
)
from ignite.contrib.handlers.tqdm_logger import ProgressBar
from ignite.engine import (
    Events,
    create_supervised_evaluator,
    create_supervised_trainer,
)
from ignite.contrib.metrics import ROC_AUC, RocCurve
from ignite.metrics import (
    Accuracy,
    Precision,
    Recall,
    ConfusionMatrix,
)
import pickle as pk
import numpy as np
from ignite.handlers import Checkpoint, DiskSaver, TerminateOnNan
from ignite.metrics import Loss, MeanAbsoluteError
from sklearn.metrics import mean_absolute_error
from torch import nn
from data import get_train_val_loaders
from config import TrainingConfig
from models.pyg_att import Matformer

from jarvis.db.jsonutils import dumpjson
import json
import pprint

import os
from models.fusionmodel import FusionModel, FusionModelConfig, FusionLoss
from losses import (
    CombinedLoss,
    LogMAE,
    RecallAtKLoss,
    compute_recall_at_k,
    evaluate_recall_at_k,
    format_recall,
    recall_metric_name,
)
import logger
from metrics import (
    bootstrap_recall_ci,
    compute_metrics,
    format_metrics,
    metrics_from_outputs,
    recall_at_k_counts,
)

# torch config
torch.set_default_dtype(torch.float32)

device = "cpu"
if torch.cuda.is_available():
    device = torch.device("cuda")


def _model_applies_link(net) -> bool:
    """模型内部是否已内置 link 函数（Matformer / FusionModel 在 link='log' 时会自己取 exp）。

    用于修复"预测写出时重复取 exp"的历史 bug。
    """
    return getattr(net, "link", None) is not None


def _to_original_scale(t, config, net=None):
    """把模型输出从"训练空间"还原到原始物理量纲。

    * ``log_target=True``：训练标签做了 log1p，预测需用 expm1 还原；
    * ``link='log'`` 且模型内部**没有**内置 link 时才额外取 exp
      （模型内置了 link 时再取一次 exp 会导致预测值爆炸）；
    * ``prediction_min/max``：在 **log 空间先裁剪再 expm1** —— 这样能避免 log 空间的
      极端值（如 20~80）被指数放大成 1e8~1e59 的"天文数字"，是治爆炸的第二道闸门。
    """
    if getattr(config, "task", "regression") != "regression":
        return t
    out = t
    pmin = getattr(config, "prediction_min", None)
    pmax = getattr(config, "prediction_max", None)
    if getattr(config, "log_target", False) and (pmin is not None or pmax is not None):
        lo = float(np.log1p(max(float(pmin), 0.0))) if pmin is not None else None
        hi = float(np.log1p(float(pmax))) if pmax is not None else None
        out = torch.clamp(out, min=lo, max=hi)
    if config.link == "log" and not (net is not None and _model_applies_link(net)):
        out = torch.exp(out)
    if getattr(config, "log_target", False):
        # 目标变换空间 -> 原始物理量纲（log1p 或 Box-Cox，由 target_transform 决定）
        from target_transform import inverse_torch

        out = inverse_torch(
            out,
            str(getattr(config, "target_transform", "log1p") or "log1p"),
            float(getattr(config, "boxcox_lambda", 0.0) or 0.0),
        )
    if pmin is not None or pmax is not None:
        out = torch.clamp(out, min=None if pmin is None else float(pmin),
                          max=None if pmax is None else float(pmax))
    return out


def activated_output_transform(output):
    """Exponentiate output."""
    y_pred, y = output
    y_pred = torch.exp(y_pred)
    y_pred = y_pred[:, 1]
    return y_pred, y


def make_standard_scalar_and_pca(output):
    """Use standard scalar and PCS for multi-output data."""
    sc = pk.load(open(os.path.join(tmp_output_dir, "sc.pkl"), "rb"))
    y_pred, y = output
    y_pred = torch.tensor(sc.transform(y_pred.cpu().numpy()), device=device)
    y = torch.tensor(sc.transform(y.cpu().numpy()), device=device)
    return y_pred, y


def thresholded_output_transform(output):
    """Round off output."""
    y_pred, y = output
    y_pred = torch.round(torch.exp(y_pred))
    # print ('output',y_pred)
    return y_pred, y


def group_decay(model):
    """Omit weight decay from bias and batchnorm params."""
    decay, no_decay = [], []

    for name, p in model.named_parameters():
        if "bias" in name or "bn" in name or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    return [
        {"params": decay},
        {"params": no_decay, "weight_decay": 0},
    ]


def _make_clipping_optimizer_cls(base_cls, trainable_params, max_norm):
    """生成一个"每次 step 前先裁剪梯度"的优化器子类。

    为什么用子类而不是包装 optimizer.step：PyTorch 的 LRScheduler 会执行
    ``opt.step = wrap_step(opt.step)``，其中 ``wrap_step`` 访问 ``step_fn.__func__``，
    要求 ``step`` 是**绑定方法**；直接赋值一个闭包会抛
    ``AttributeError: 'function' object has no attribute '__func__'``。
    子类的 ``step`` 是绑定方法，因此与调度器/Checkpoint 完全兼容。
    """

    class _GradClipping(base_cls):
        def step(self, closure=None):
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_norm)
            return super().step(closure)

    _GradClipping.__name__ = "GradClipping" + base_cls.__name__
    return _GradClipping


def setup_optimizer(params, config: TrainingConfig):
    """Set up optimizer for param groups.（新增：可选梯度裁剪）"""
    if config.optimizer == "adamw":
        opt_cls = torch.optim.AdamW
        opt_kwargs = dict(lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer == "sgd":
        opt_cls = torch.optim.SGD
        opt_kwargs = dict(
            lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器：{config.optimizer}")

    clip = getattr(config, "grad_clip_norm", None)
    if clip is not None:
        flat = []
        for g in (params if isinstance(params, (list, tuple)) else [params]):
            flat.extend(g["params"] if isinstance(g, dict) else [g])
        opt_cls = _make_clipping_optimizer_cls(opt_cls, flat, float(clip))
        print(f"[train] 已启用梯度裁剪（step 前 clip_grad_norm_）：max_norm={clip}")

    return opt_cls(params, **opt_kwargs)


def train_dgl(
    config: Union[TrainingConfig, Dict[str, Any]],
    model: nn.Module = None,
    train_val_test_loaders=[],
    test_only=False,
    use_save=True,
    mp_id_list=None,
):
    """
    `config` should conform to matformer.conf.TrainingConfig, and
    if passed as a dict with matching keys, pydantic validation is used
    """

    
    print(config)
    if type(config) is dict:
        try:
            config = TrainingConfig(**config)
        except Exception as exp:
            print("Check", exp)
            print('error in converting to training config!')
    import os
    
    if not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir)
    checkpoint_dir = os.path.join(config.output_dir)
    deterministic = False
    classification = False
    print("config:")
    tmp = config.dict()
    f = open(os.path.join(config.output_dir, "config.json"), "w")
    f.write(json.dumps(tmp, indent=4))
    f.close()
    global tmp_output_dir
    tmp_output_dir = config.output_dir
    pprint.pprint(tmp) 
    if config.classification_threshold is not None:
        classification = True
    if config.random_seed is not None:
        deterministic = True
        ignite.utils.manual_seed(config.random_seed)

    line_graph = True
    if not train_val_test_loaders:
        # use input standardization for all real-valued feature sets
        (
            train_loader,
            val_loader,
            test_loader,
            prepare_batch,
            mean_train,
            std_train,
            bec_stats
        ) = get_train_val_loaders(
            config=config,  # 新增：传入config参数
            custom_df=None,
            dataset=config.dataset,
            target=config.target,
            n_train=config.n_train,
            n_val=config.n_val,
            n_test=config.n_test,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
            batch_size=config.batch_size,
            atom_features=config.atom_features,
            neighbor_strategy=config.neighbor_strategy,
            standardize=config.atom_features != "cgcnn",
            line_graph=line_graph,
            id_tag=config.id_tag,
            pin_memory=config.pin_memory,
            workers=config.num_workers,
            save_dataloader=config.save_dataloader,
            use_canonize=config.use_canonize,
            filename=config.filename,
            cutoff=config.cutoff,
            max_neighbors=config.max_neighbors,
            output_features=config.model.output_features,
            classification_threshold=config.classification_threshold,
            target_multiplication_factor=config.target_multiplication_factor,
            standard_scalar_and_pca=config.standard_scalar_and_pca,
            keep_data_order=config.keep_data_order,
            output_dir=config.output_dir,
            matrix_input=config.matrix_input,
            pyg_input=config.pyg_input,
            use_lattice=config.use_lattice,
            use_angle=config.use_angle,
            use_save=use_save,
            mp_id_list=mp_id_list,
            model_name=config.model.name,  # 新增：传递模型名称
            log_target=config.log_target,  # 新增：标签对数变换（解决预测值压缩）
            # 新增：高值区加权采样（长尾数据里让高介电常数样本获得更多梯度）
            high_value_sampling=bool(getattr(config, "high_value_sampling", False)),
            high_value_threshold=float(getattr(config, "high_value_threshold", 50.0)),
            high_value_weight=float(getattr(config, "high_value_weight", 3.0)),
            target_transform=str(getattr(config, "target_transform", "none") or "none"),
            boxcox_lambda=getattr(config, "boxcox_lambda", None),
        )
    else:
        train_loader = train_val_test_loaders[0]
        val_loader = train_val_test_loaders[1]
        test_loader = train_val_test_loaders[2]
        prepare_batch = train_val_test_loaders[3]

    # ---- 新增：若启用了 Box-Cox，把训练集拟合出的 λ 读回来（供逆变换使用）----
    if str(getattr(config, "target_transform", "none")) == "boxcox":
        try:
            import json as _json

            _p = os.path.join(config.output_dir, "boxcox_lambda.json")
            if os.path.exists(_p):
                with open(_p, "r", encoding="utf-8") as _f:
                    config.boxcox_lambda = float(_json.load(_f)["lambda"])
                print(f"[target] 读回 Box-Cox λ = {config.boxcox_lambda:.4f}")
        except Exception as _e:
            print("[target] 读取 boxcox_lambda.json 失败，使用配置值：", _e)


    # 定义融合模型专用的 prepare_batch 函数
    def prepare_batch_fusion(batch, device=device, non_blocking=False):
        """
        为融合模型准备输入：同时处理结构数据和电子特征
        参数：
            batch: 包含结构数据和电子特征的批处理元组
            device: 计算设备（cpu/gpu）
            non_blocking: 是否启用非阻塞数据传输（匹配Ignite调用）
        返回：
            model_input: 融合模型的输入（包含结构数据和电子特征）
            target: 目标值张量
        """
        # 1. 解析批处理数据（根据__getitem__的返回格式：(g, lg, lattice, label)）
        g, lg, lattice, target = batch  # 从元组中提取各组件

        #model_input, target = prepare_batch(batch)

        # 2. 将结构数据移动到设备
        g = g.to(device, non_blocking=non_blocking)
        lg = lg.to(device, non_blocking=non_blocking) if lg is not None else None
        lattice = lattice.to(device, non_blocking=non_blocking)
        structure_data = (g, lg, lattice)  # 保持与Matformer输入格式一致
        
        # 3. 提取电子特征（从图对象g中获取，因__getitem__已将其存入g）
        # 注意：电子特征存储在g.electronic_features中（见graphs.py的__getitem__）
        electronic_features = g.electronic_features.to(device, non_blocking=non_blocking)

        # 3.1 新增：提取电子特征掩码 [B, max_atoms]（1=真实原子，0=padding）
        #     供电子编码器做注意力屏蔽 + 掩码均值池化；PyG 可能把它拼成一维，这里统一 reshape。
        electronic_mask = getattr(g, "electronic_mask", None)
        if electronic_mask is not None:
            electronic_mask = electronic_mask.to(device, non_blocking=non_blocking).float()
            if electronic_mask.dim() == 1:
                electronic_mask = electronic_mask.view(electronic_features.shape[0], -1)

        # 3.2 新增：提取物理先验基线特征 [B, 2]（Penn 模型项 + BEC 离子极化项）
        physics_features = getattr(g, "physics_features", None)
        if physics_features is not None:
            physics_features = physics_features.to(device, non_blocking=non_blocking).float()

        # 4. 目标值移动到设备
        target = target.to(device, non_blocking=non_blocking)
        
        # 5. 构造融合输入对象
        class FusionInput:
            def __init__(self, structure_data, electronic_features, electronic_mask=None,
                         physics_features=None):
                self.structure_data = structure_data  # 结构分支输入
                self.electronic_features = electronic_features  # 电子分支输入
                self.electronic_mask = electronic_mask  # 电子分支 padding 掩码
                self.physics_features = physics_features  # 物理基线特征（物理先验）

        return (
            FusionInput(structure_data, electronic_features, electronic_mask, physics_features),
            target,
        )
    
    #prepare_batch = partial(prepare_batch, device=device)
    if config.model.name == "fusion_model":
        # 融合模型使用新的 prepare_batch_fusion
        prepare_batch = prepare_batch_fusion
    else:
        # 原有模型使用默认的 prepare_batch
        prepare_batch = prepare_batch
    if classification:
        config.model.classification = True
    # define network, optimizer, scheduler
    _model = {
        "matformer" : Matformer,
        "fusion_model": FusionModel  # 新增融合模型
    }
    if std_train is None:
        std_train = 1.0

        # ================= 插入开始 =================
    print("\n" + "="*40)
    print(f"DEBUG: std_train 的值是: {std_train}")
    print("="*40 + "\n")



    if model is None:
        # 区分模型类型，使用对应的配置
        if config.model.name == "fusion_model":
            # 融合模型需要FusionModelConfig
            fusion_config = FusionModelConfig(
                matformer_config=config.model.matformer_config,
                electronic_config=config.model.electronic_config,
                task=config.task,  # 从TrainingConfig中获取任务类型
                link=config.link,  # 链接函数
                # 修复：原来的构造没有传 fusion_method/fusion_dim，导致模型永远用默认的
                # concat（配置里写 "attention" 实际从未生效，且 attention 分支本身也有 bug）
                fusion_method=str(getattr(config.model, "fusion_method", "concat")),
                fusion_dim=int(getattr(config.model, "fusion_dim", 256)),
                fusion_heads=int(getattr(config.model, "fusion_heads", 8)),
                # 新增：方法级开关（物理先验基线残差学习 + 电子语境注入消息传递）
                physics_baseline=bool(getattr(config.model, "physics_baseline", True)),
                physics_prior_log_eps=float(
                    getattr(config.model, "physics_prior_log_eps", 2.7)
                ),
                elec_injection=bool(getattr(config.model, "elec_injection", True)),
                log_target=bool(getattr(config, "log_target", False)),
            )
            net = _model.get(config.model.name)(fusion_config)
            print(
                "[model] 融合方式={} 头数={} | 物理基线残差学习={} | 电子语境注入消息传递={} | log空间={}".format(
                    net.fusion_method,
                    getattr(net, "fusion_heads", "-"),
                    net.physics_baseline,
                    net.elec_injection,
                    config.log_target,
                )
            )
            if net.physics_baseline and not config.log_target:
                print("[model] 物理基线在非 log 空间下不会生效（请开启 log_target=True）")
        else:
            # 原有Matformer逻辑
            net = _model.get(config.model.name)(config.model)
        print("模型配置:")
        pprint.pprint(config.model.dict())
    else:
        net = model

    net.to(device)
    if config.distributed:
        import torch.distributed as dist
        import os

        def setup(rank, world_size):
            os.environ["MASTER_ADDR"] = "localhost"
            os.environ["MASTER_PORT"] = "12355"

            # initialize the process group
            dist.init_process_group("gloo", rank=rank, world_size=world_size)

        def cleanup():
            dist.destroy_process_group()

        setup(2, 2)
        net = torch.nn.parallel.DistributedDataParallel(
            net
        )
    params = group_decay(net)
    optimizer = setup_optimizer(params, config)   # 梯度裁剪已在 setup_optimizer 内以子类方式启用

    if config.scheduler == "none":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: 1.0
        )

    elif config.scheduler == "onecycle":
        steps_per_epoch = len(train_loader)
        # pct_start 可配：150 epoch 下默认 0.3 = 45 个 epoch 都在预热，明显偏长
        # （实测前 ~17 个 epoch 的预测几乎无信息量），推荐 0.1 左右。
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            epochs=config.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=float(getattr(config, "pct_start", 0.3)),
            div_factor=float(getattr(config, "div_factor", 25.0)),
            final_div_factor=float(getattr(config, "final_div_factor", 1e4)),
        )
        print(
            "[lr] OneCycleLR: max_lr={} epochs={} steps/epoch={} pct_start={} "
            "div_factor={} final_div_factor={}".format(
                config.learning_rate, config.epochs, steps_per_epoch,
                getattr(config, "pct_start", 0.3),
                getattr(config, "div_factor", 25.0),
                getattr(config, "final_div_factor", 1e4),
            )
        )
    elif config.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=100000,
            gamma=0.96,
        )
    elif config.scheduler == "cosine":
        # 修复：原实现把 step 挂在 ITERATION_COMPLETED 上，但 T_max=epochs，
        # 于是余弦只在最初 ~epochs 次迭代内退火完（约 9 个 epoch）就贴地，
        # 后面几百个 epoch 都以 eta_min 训练 —— 这是历史 cosine 实验
        # （baseline_cosine MAE 28.08，最差）的直接原因。
        # 这里改为按 **epoch** 步进，T_max=总 epoch 数，余弦覆盖整个训练。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config.epochs)),
            eta_min=1e-6,
        )
        print(
            f"[lr] CosineAnnealingLR: T_max={config.epochs} epoch（按 epoch 步进，已修复原实现）"
        )


    # select configured loss function
    criteria = {
        "mse": nn.MSELoss(),
        "l1": nn.L1Loss(),
    }
    # 基础损失：融合模型沿用 FusionLoss，其它模型按 config.criterion 选择
    if config.model.name == "fusion_model":
        # 融合模型使用FusionLoss
        base_criterion = FusionLoss(task=config.task)
    else:
        # 原有损失函数逻辑
        base_criterion = criteria.get(config.criterion, criteria["mse"])

    # ---- 新增：Huber 基础损失（抑制"少数极端样本把预测拉飞"）----
    # MSE 在变换空间仍会去追极端样本，导致低值样本被预测成高值；Huber 对超过 δ 的
    # 误差转为线性惩罚，从而显著降低这类"跑飞"。
    if str(getattr(config, "base_loss", "mse")) == "huber" and config.task == "regression":
        _delta = float(getattr(config, "huber_delta", 0.3))
        base_criterion = nn.HuberLoss(delta=_delta)
        print(f"[loss] 基础损失改为 HuberLoss(delta={_delta})（抑制极端样本追高）")

    # 可选：MSE + λ × Recall@K 组合损失（把"召回率"写进优化目标）
    if config.criterion == "combined_recall":
        if config.normalize_mse:
            print(
                "[loss] ⚠ 警告：normalize_mse=True。对照实验表明它会让预测值标准差"
                "坍缩到真实值的 ~0.2 倍（回归梯度被削弱约 3 个数量级），"
                "除非你在做该消融，否则建议改为 False。"
            )
        criterion = CombinedLoss(
            base_criterion=base_criterion,
            k_ratio=config.k_ratio,
            tau=config.tau,
            lambda_recall=config.lambda_recall,
            normalize_mse=config.normalize_mse,
            lambda_var=config.lambda_var,
        )
        print(
            "[loss] 启用 CombinedLoss: MSE + {:.4g} x Recall@{:.0%} + {:.4g} x 防坍缩项 "
            "(tau={}, normalize_mse={})".format(
                config.lambda_recall,
                config.k_ratio,
                config.lambda_var,
                config.tau,
                config.normalize_mse,
            )
        )
    else:
        criterion = base_criterion
        if config.lambda_var > 0:
            # 不用组合损失时，也允许单独开启防坍缩正则
            criterion = CombinedLoss(
                base_criterion=base_criterion,
                k_ratio=config.k_ratio,
                tau=config.tau,
                lambda_recall=0.0,
                normalize_mse=False,
                lambda_var=config.lambda_var,
            )
            print(f"[loss] 已启用防坍缩正则：λ_var={config.lambda_var}（λ_recall=0）")

    # ---- 新增：④ 多任务辅助损失（模型 side-channel 提供 aux 预测）----
    if bool(getattr(config, "aux_task", False)):
        from losses import AuxTaskLoss

        _n_aux_params = 0
        try:
            _n_aux_params = sum(
                p.numel() for n, p in net.named_parameters() if "aux_head" in n
            )
        except Exception:
            pass
        if _n_aux_params == 0:
            print("[loss] ⚠ aux_task=True 但模型没有 aux_head（检查 model.aux_task 配置）")
        else:
            criterion = AuxTaskLoss(criterion, net, lambda_aux=float(config.lambda_aux))
            print(
                f"[loss] 已启用辅助任务（电子特征重建）：λ_aux={config.lambda_aux}，"
                f"辅助头参数量={_n_aux_params}"
            )

    if config.log_target:
        print(
            "[loss] 目标变换={}：训练/早停在该空间，预测写出时用逆变换还原".format(
                getattr(config, "target_transform", "log1p") or "log1p"
            )
        )
    # set up training engine and evaluators
    # 现在标签不再标准化，直接在原始物理量纲上计算 MAE
    metrics = {
        "loss": Loss(criterion),
        "mae": MeanAbsoluteError(),
        "neg_mae": -1.0 * MeanAbsoluteError(),
        # log 空间 MAE：跨数量级目标更合理的口径；log_target=True 时等价于 mae
        "mae_log": Loss(LogMAE(already_log=config.log_target)),
        "neg_mae_log": -1.0 * Loss(LogMAE(already_log=config.log_target)),
    }
    if (isinstance(criterion, CombinedLoss) or type(criterion).__name__ == 'AuxTaskLoss'):
        # 额外记录"纯 MSE"指标，便于与基础实验对比
        metrics["mse_only"] = Loss(base_criterion)

    # 早停 / 最优权重使用的指标（必须是"越大越好"的名字）
    checkpoint_metric = "accuracy" if classification else str(config.checkpoint_metric)
    if not classification and checkpoint_metric not in metrics:
        raise ValueError(
            f"checkpoint_metric='{checkpoint_metric}' 不在可用指标 "
            f"{sorted(metrics)} 中（请使用 neg_mae / neg_mae_log 这类越大越好的指标名）"
        )
    trainer = create_supervised_trainer(
        net,
        optimizer,
        criterion,
        prepare_batch=prepare_batch,
        device=device,
        deterministic=deterministic,
    )
# ========== 在 trainer 创建之后，加上这一整段 ==========
    # from ignite.engine import Events

    # def clip_grad(engine):
    #     torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)

    # trainer.add_event_handler(Events.ITERATION_COMPLETED, clip_grad)

    evaluator = create_supervised_evaluator(
        net,
        metrics=metrics,
        prepare_batch=prepare_batch,
        device=device,
    )
    train_evaluator = create_supervised_evaluator(
        net,
        metrics=metrics,
        prepare_batch=prepare_batch,
        device=device,
    )
    if test_only:

        checkpoint_path = os.environ["GEMNET_CHECKPOINT"]
        checkpoint_tmp = torch.load(checkpoint_path, map_location=device)
        
        # 修复Checkpoint加载（之前的旧问题，顺带修复）
        state_dict = checkpoint_tmp
        if next(iter(state_dict.keys())).startswith("module."):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        elif "model" in state_dict:
            state_dict = state_dict["model"]
        net.load_state_dict(state_dict, strict=False)
        
        net.eval()
        targets = []
        predictions = []
        import time
        t1 = time.time()

        first_batch_logged = False

        for dat in test_loader:
            # 通过 prepare_batch 得到模型输入和对应目标
            model_input, target = prepare_batch(dat)

            try:
                # 推理阶段关闭梯度，节省显存并避免不必要的计算图
                with torch.no_grad():
                    out_data = net(model_input)
                success_flag = 1
            except Exception as e:
                print(f'数据处理错误: {str(e)}')
                success_flag = 0
            
            if success_flag > 0:
                # 统一还原到原始物理量纲：
                #   * 修复 link='log' 时被重复取 exp 的历史 bug；
                #   * log_target=True 时把 log1p 空间的预测/标签用 expm1 还原。
                out_data = _to_original_scale(out_data, config, net)
                target_report = _to_original_scale(target, config, net)

                # 每个 batch 只追加一次同样数量的真实值和预测值
                targets.extend(target_report.cpu().detach().numpy().flatten().tolist())
                predictions.extend(out_data.cpu().detach().numpy().flatten().tolist())

                # 只在第一个有效 batch 打印若干样本，避免刷屏
                if not first_batch_logged:
                    print("前几个样本（标准化前）的 target & pred：")
                    for t, p in zip(
                        target_report.cpu().detach().numpy().flatten()[:10],
                        out_data.cpu().detach().numpy().flatten()[:10]
                    ):
                        print("  target =", t, "pred =", p, "abs_err =", abs(t - p))
                    first_batch_logged = True

        t2 = time.time()
        # 验证维度（新增）
        print(f"最终真实值数量：{len(targets)}，预测值数量：{len(predictions)}")
        assert len(targets) == len(predictions), "真实值和预测值数量不匹配！"

        # 计算 MAE（标签已不再标准化，这里直接在原始物理量纲上计算）
        targets = np.array(targets, dtype="float")
        predictions = np.array(predictions, dtype="float")

        # 调试信息：打印统计量
        print(f"\n=== 测试集统计信息 ===")
        print(f"Targets 范围: [{targets.min():.4f}, {targets.max():.4f}], 均值: {targets.mean():.4f}, 标准差: {targets.std():.4f}")
        print(f"Predictions 范围: [{predictions.min():.4f}, {predictions.max():.4f}], 均值: {predictions.mean():.4f}, 标准差: {predictions.std():.4f}")
        print(f"预测值为负数的样本数: {(predictions < 0).sum()} / {len(predictions)} ({100*(predictions < 0).sum()/len(predictions):.1f}%)")
        print(f"Targets 中最小正值: {targets[targets > 0].min() if (targets > 0).any() else 'N/A'}")
        
        # 计算“蠢 baseline”：全部预测为测试集标签均值
        baseline_pred = np.full_like(targets, fill_value=targets.mean())
        baseline_mae = mean_absolute_error(targets, baseline_pred)
        
        # 计算更合理的评估指标
        targets_std = targets.std()
        targets_mean = targets.mean()
        targets_range = targets.max() - targets.min()
        
        if config.task == "regression":
            test_mae = mean_absolute_error(targets, predictions)
            
            # 相对误差指标（更合理）
            relative_mae_pct = (test_mae / targets_mean * 100) if targets_mean != 0 else np.nan
            mae_per_std = test_mae / targets_std if targets_std > 0 else np.nan
            mae_per_range = test_mae / targets_range if targets_range > 0 else np.nan
            
            # 计算 R² 分数
            from sklearn.metrics import r2_score
            r2 = r2_score(targets, predictions)
            
            print(f"\n=== 评估指标（原始物理量纲）===")
            print(f"Test MAE: {test_mae:.4f}")
            print(f"Baseline MAE (预测为均值): {baseline_mae:.4f}")
            
            if test_mae > baseline_mae:
                print(f"⚠️  警告：模型 MAE ({test_mae:.4f}) 比 Baseline ({baseline_mae:.4f}) 还差 {(test_mae - baseline_mae):.4f}")
            else:
                improvement = baseline_mae - test_mae
                improvement_pct = (improvement / baseline_mae * 100) if baseline_mae > 0 else 0
                print(f"✓  模型比 Baseline 好 {improvement:.4f} ({improvement_pct:.2f}%)")
            
            print(f"\n--- 相对误差指标（更合理） ---")
            print(f"MAE / 标签均值: {mae_per_std:.4f} 个标准差 ({mae_per_std*100:.2f}%)")
            print(f"MAE / 标签标准差: {mae_per_std:.4f} (相对误差)")
            print(f"MAE / 标签范围: {mae_per_range:.4f} ({mae_per_range*100:.2f}%)")
            print(f"R² 分数: {r2:.4f} (1.0 为完美，0 为与 baseline 相同，负数为更差)")
            print("=" * 50)
            
            # 参考：常见数据集的 MAE 评估标准
            if mae_per_std < 0.2:
                print("✓ MAE < 0.2 个标准差：优秀")
            elif mae_per_std < 0.5:
                print("✓ MAE < 0.5 个标准差：良好")
            elif mae_per_std < 1.0:
                print("○ MAE < 1.0 个标准差：可接受")
            else:
                print("⚠ MAE > 1.0 个标准差：可能需要改进")
        elif config.task == "classification":
            
            test_auc = roc_auc_score(targets, predictions)
            print(f"Test ROC AUC: {test_auc:.4f}")
        
        print(f"Total test time: {t2 - t1:.2f} seconds")
        print(f"有效测试样本数：{len(targets)}")  # 验证样本数是否正确
        # 统一指标：MAE / R² / RMSLE / std比 / 标定斜率 / Spearman / Recall@K + 常量基线
        try:
            _m = compute_metrics(targets, predictions, k_values=config.recall_k_values)
            print("[指标] test: " + format_metrics(_m, config.recall_k_values))
            _p, _lo, _hi = bootstrap_recall_ci(targets, predictions, 0.1)
            _hits, _cnt = recall_at_k_counts(targets, predictions, 0.1)
            print(
                f"[Recall@K] test Recall@10%={_p:.4f} 95%CI=[{_lo:.4f}, {_hi:.4f}] "
                f"({_hits}/{_cnt}；前 10% 样本数很少时区间很宽，差异需配对检验)"
            )
            if not _m.get("beats_const", 1.0):
                print(
                    "⚠ 注意：模型 MAE 差于【常量预测基线】"
                    f"（{_m['mae']:.3f} vs {_m['const_mae']:.3f}）"
                )
            if _m.get("std_ratio", 1.0) < 0.5:
                print(
                    f"⚠ 注意：预测值标准差只有真实值的 {_m['std_ratio'] * 100:.1f}%"
                    "（预测值被压缩 / 方差坍缩）→ 建议开启 log_target 或 lambda_var"
                )
        except Exception as _exp:
            print("指标计算失败:", _exp)
        #return test_mae if config.task == "regression" else test_auc

        
    # ignite event handlers:
    trainer.add_event_handler(Events.EPOCH_COMPLETED, TerminateOnNan())

    # apply learning rate scheduler
    trainer.add_event_handler(
        Events.ITERATION_COMPLETED, lambda engine: scheduler.step()
    )

    if config.write_checkpoint:
        # model checkpointing
        to_save = {
            "model": net,
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "trainer": trainer,
        }
        handler = Checkpoint(
            to_save,
            DiskSaver(checkpoint_dir, create_dir=True, require_empty=False),
            n_saved=2,
            global_step_transform=lambda *_: trainer.state.epoch,
        )
        trainer.add_event_handler(Events.EPOCH_COMPLETED, handler)
        # evaluate save（用 checkpoint_metric 选最优权重：log_target 时建议 neg_mae_log）
        to_save = {"model": net}
        handler = Checkpoint(
            to_save,
            DiskSaver(checkpoint_dir, create_dir=True, require_empty=False),
            n_saved=5,
            filename_prefix='best',
            score_name=checkpoint_metric,
            global_step_transform=lambda *_: trainer.state.epoch,
        )
        evaluator.add_event_handler(Events.EPOCH_COMPLETED, handler)
    if config.progress:
        pbar = ProgressBar()
        pbar.attach(trainer, output_transform=lambda x: {"loss": x})
        # pbar.attach(evaluator,output_transform=lambda x: {"mae": x})

    history = {
        "train": {m: [] for m in metrics.keys()},
        "validation": {m: [] for m in metrics.keys()},
    }

    # ========= 新增：Recall@K / 组合损失相关的日志状态 =========
    # 是否在验证集上评估 Recall@K：
    #   config.eval_recall_at_k is None  -> 自动（criterion="combined_recall" 时开启）
    #   config.eval_recall_at_k is False -> 强制关闭（不跑任何额外验证，速度最快）
    #   config.eval_recall_at_k is True  -> 强制开启
    if config.eval_recall_at_k is None:
        recall_eval_enabled = (config.criterion == "combined_recall")
    else:
        recall_eval_enabled = bool(config.eval_recall_at_k)
    # 每 N 个 epoch 评估一次（1=每个 epoch）；配合下面的缓存复用，开销可忽略
    recall_eval_every = max(1, int(getattr(config, "recall_eval_every", 1) or 1))
    if not recall_eval_enabled:
        print(
            "[Recall@K] 每个 epoch 的验证集 Recall@K 评估已关闭"
            "（eval_recall_at_k=False）；训练速度不受影响，"
            "测试集仍会输出完整指标。"
        )
    # 逐 iteration 收集的组合损失分项（epoch 末取平均后打印并清空）
    loss_component_buffer = {"mse": [], "recall": [], "total": [], "var": []}
    loss_history = {"mse": [], "recall": [], "total": [], "var": []}
    recall_history = []

    if (isinstance(criterion, CombinedLoss) or type(criterion).__name__ == 'AuxTaskLoss'):

        @trainer.on(Events.ITERATION_COMPLETED)
        def _collect_loss_components(engine):
            """记录每个 iteration 的损失分项，供 epoch 级日志使用。"""
            comp = criterion.last_components()
            loss_component_buffer["mse"].append(comp["loss_mse"])
            loss_component_buffer["recall"].append(comp["loss_recall"])
            loss_component_buffer["total"].append(comp["loss_total"])
            loss_component_buffer["var"].append(comp["loss_var"])

    # =========================================================

    eos = None
    if config.store_outputs:
        # in history["EOS"]（同时被 Recall@K 评估复用以避免二次前向）
        eos = EpochOutputStore()
        eos.attach(evaluator)
        train_eos = EpochOutputStore()
        train_eos.attach(train_evaluator)

    # collect evaluation performance
    @trainer.on(Events.EPOCH_COMPLETED)
    def log_results(engine):
        """Print training and validation metrics to console."""

        evaluator.run(val_loader)

        vmetrics = evaluator.state.metrics
        for metric in metrics.keys():
            vm = vmetrics[metric]
            t_metric = metric
            if metric == "roccurve":
                vm = [k.tolist() for k in vm]
            if isinstance(vm, torch.Tensor):
                vm = vm.cpu().numpy().tolist()

            history["validation"][metric].append(vm)

        
        
        epoch_num = len(history["validation"][t_metric])
        if epoch_num % 20 == 0:
            train_evaluator.run(train_loader)
            tmetrics = train_evaluator.state.metrics
            for metric in metrics.keys():
                tm = tmetrics[metric]
                if metric == "roccurve":
                    tm = [k.tolist() for k in tm]
                if isinstance(tm, torch.Tensor):
                    tm = tm.cpu().numpy().tolist()

                history["train"][metric].append(tm)
        else:
            tmetrics = {}
            tmetrics['mae'] = -1

        # ---- 新增：打印组合损失分项（训练集上的 MSE / Recall@K / 防坍缩项量级）----
        if (isinstance(criterion, CombinedLoss) or type(criterion).__name__ == 'AuxTaskLoss') and loss_component_buffer["mse"]:
            mean_mse = float(np.mean(loss_component_buffer["mse"]))
            mean_recall = float(np.mean(loss_component_buffer["recall"]))
            mean_total = float(np.mean(loss_component_buffer["total"]))
            mean_var = float(np.mean(loss_component_buffer["var"]))
            loss_history["mse"].append(mean_mse)
            loss_history["recall"].append(mean_recall)
            loss_history["total"].append(mean_total)
            loss_history["var"].append(mean_var)
            for _key in loss_component_buffer:
                loss_component_buffer[_key].clear()
            print(
                "[loss] epoch={} train_mse={:.4f} train_recall={:.4f} train_var={:.4f} "
                "train_total={:.4f} (lambda_recall={}, lambda_var={})".format(
                    epoch_num, mean_mse, mean_recall, mean_var, mean_total,
                    config.lambda_recall, config.lambda_var,
                )
            )

        # ---- 新增：验证集 Recall@K + 尺度诊断（与 MAE 同时输出到日志）----
        # 默认直接复用 evaluator 刚刚跑过的那一轮（eos.data），**不再做第二次前向**，
        # 因此开启后几乎不增加每个 epoch 的耗时；只有拿不到缓存时才回退到单独跑一遍。
        if recall_eval_enabled and epoch_num % recall_eval_every == 0:
            rec_stats = None
            if eos is not None and getattr(eos, "data", None):
                rec_stats = metrics_from_outputs(
                    eos.data,
                    k_values=config.recall_k_values,
                    log_target=config.log_target,
                    clip_min=getattr(config, "prediction_min", None),
                    clip_max=getattr(config, "prediction_max", None),
                    target_transform=str(getattr(config, "target_transform", "log1p") or "log1p"),
                    boxcox_lambda=float(getattr(config, "boxcox_lambda", 0.0) or 0.0),
                )
            if not rec_stats:
                rec_stats = evaluate_recall_at_k(
                    net,
                    val_loader,
                    prepare_batch,
                    device,
                    k_values=config.recall_k_values,
                    # 模型内部已内置 link（Matformer/FusionModel）时不能再乘一次 exp
                    link_exp=(
                        config.task == "regression"
                        and config.link == "log"
                        and not _model_applies_link(net)
                    ),
                    log_target=config.log_target,
                    clip_min=getattr(config, "prediction_min", None),
                    clip_max=getattr(config, "prediction_max", None),
                    target_transform=str(getattr(config, "target_transform", "log1p") or "log1p"),
                    boxcox_lambda=float(getattr(config, "boxcox_lambda", 0.0) or 0.0),
                )
            if rec_stats:
                recall_history.append(dict(rec_stats))
                recall_only = {
                    k: v for k, v in rec_stats.items() if k.startswith("Recall@")
                }
                print(
                    "[Recall@K] epoch={} val_mae={:.4f} val_rmse={:.4f} "
                    "val_std比={:.3f} val_斜率={:.4f} {}".format(
                        epoch_num,
                        rec_stats["mae"],
                        rec_stats["rmse"],
                        rec_stats.get("std_ratio", float("nan")),
                        rec_stats.get("slope", float("nan")),
                        format_recall(recall_only),
                    )
                )
                # 坍缩告警：每 10 个 epoch 提醒一次，避免刷屏
                if rec_stats.get("std_ratio", 1.0) < 0.5 and epoch_num % 10 == 0:
                    print(
                        f"   ⚠ 预测值标准差仅为真实值的 "
                        f"{rec_stats['std_ratio'] * 100:.1f}%（方差坍缩）"
                        f"；val RMSLE={rec_stats.get('mae_log', float('nan')):.4f}"
                    )
                dumpjson(
                    filename=os.path.join(config.output_dir, "history_recall.json"),
                    data=recall_history,
                )

        # for metric in metrics.keys():
        #    history["train"][metric].append(tmetrics[metric])
        #    history["validation"][metric].append(vmetrics[metric])

        if config.store_outputs:
            history["EOS"] = eos.data
            history["trainEOS"] = train_eos.data
            dumpjson(
                filename=os.path.join(config.output_dir, "history_val.json"),
                data=history["validation"],
            )
            dumpjson(
                filename=os.path.join(config.output_dir, "history_train.json"),
                data=history["train"],
            )
        if config.progress:
            pbar = ProgressBar()
            if not classification:
                pbar.log_message(f"Val_MAE: {vmetrics['mae']:.4f}")
                pbar.log_message(f"Train_MAE: {tmetrics['mae']:.4f}")
            else:
                pbar.log_message(f"Train ROC AUC: {tmetrics['rocauc']:.4f}")
                pbar.log_message(f"Val ROC AUC: {vmetrics['rocauc']:.4f}")

    if config.n_early_stopping is not None:
        # 早停使用的指标（默认 neg_mae；log_target 时 MAE 本身即 log 空间误差）
        my_metrics = checkpoint_metric

        def default_score_fn(engine):
            score = engine.state.metrics[my_metrics]
            return score

        es_handler = EarlyStopping(
            patience=config.n_early_stopping,
            score_function=default_score_fn,
            trainer=trainer,
        )
        evaluator.add_event_handler(Events.EPOCH_COMPLETED, es_handler)
    # optionally log results to tensorboard
    if config.log_tensorboard:

        tb_logger = TensorboardLogger(
            log_dir=os.path.join(config.output_dir, "tb_logs", "test")
        )
        for tag, evaluator in [
            ("training", train_evaluator),
            ("validation", evaluator),
        ]:
            tb_logger.attach_output_handler(
                evaluator,
                event_name=Events.EPOCH_COMPLETED,
                tag=tag,
                metric_names=["loss", "mae"],
                global_step_transform=global_step_from_engine(trainer),
            )
    if not test_only:
        trainer.run(train_loader, max_epochs=config.epochs)

        # ---- 新增：用"最优 checkpoint"而不是最后一个 epoch 出最终结果 ----
        # 背景：测试集指标此前取自训练结束时的模型，但最优验证指标往往在中途
        # （实测：T3 最优 log-MAE 0.3153 @epoch191，而最后是 0.3882；且末期出现过
        #  预测爆炸的 epoch）。这里按 checkpoint_metric 选出最优权重并重新加载。
        if bool(getattr(config, "use_best_checkpoint_for_test", False)):
            try:
                import glob as _glob
                import re as _re

                _cands = _glob.glob(os.path.join(checkpoint_dir, "best_model_*.pt"))

                def _ckpt_score(p):
                    mt = _re.search(r"neg_mae=(-?[\d.eE+]+)\.pt$", os.path.basename(p))
                    return float(mt.group(1)) if mt else -1e18

                if _cands:
                    _best = max(_cands, key=_ckpt_score)
                    _ckpt = torch.load(_best, map_location=device)
                    _state = _ckpt.get("model", _ckpt) if isinstance(_ckpt, dict) else _ckpt
                    net.load_state_dict(_state)
                    print(
                        f"[checkpoint] 已加载最优权重用于最终评估：{os.path.basename(_best)} "
                        f"(score={_ckpt_score(_best):.4f})"
                    )

                    # ---- ③ 两阶段：冻结两个编码器，只用小学习率微调预测头 ----
                    # 目的：编码器已经学到通用表征，最后用低学习率把头"校准"到当前数据分布，
                    # 同时避免编码器继续追逐极端样本（配合 Huber 损失抑制跑飞）。
                    _ft_epochs = int(getattr(config, "head_finetune_epochs", 0) or 0)
                    if _ft_epochs > 0:
                        try:
                            _head_keys = ("fc_head", "fusion_layer", "attention", "cross_attn",
                                          "attn_norm", "physics_head", "physics_scale_raw",
                                          "aux_head", "elec_kv_proj")
                            _frozen = 0
                            for _n, _p in net.named_parameters():
                                _is_head = any(k in _n for k in _head_keys)
                                _p.requires_grad = bool(_is_head)
                                if not _is_head:
                                    _frozen += 1
                            _ft_opt = torch.optim.AdamW(
                                [p for p in net.parameters() if p.requires_grad],
                                lr=float(getattr(config, "head_finetune_lr", 2e-4)),
                                weight_decay=config.weight_decay,
                            )
                            _ft_trainer = create_supervised_trainer(
                                net, _ft_opt, criterion, device,
                                prepare_batch=prepare_batch,
                            )
                            print(
                                f"[finetune] 开始头部微调：{_ft_epochs} epoch，"
                                f"lr={getattr(config, 'head_finetune_lr', 2e-4)}，"
                                f"冻结 {_frozen} 个参数张量（仅训练预测头）"
                            )
                            _ft_trainer.run(train_loader, max_epochs=_ft_epochs)
                            print(
                                f"[finetune] 完成。最终训练损失={float(_ft_trainer.state.output):.4f}"
                            )
                        except Exception as _e3:
                            print("[finetune] 头部微调失败（继续用当前权重）：", _e3)
                    # 让验证集产物（history_recall / 验证集 CSV）与测试集口径一致
                    if recall_eval_enabled:
                        try:
                            evaluator.run(val_loader)
                        except Exception as _e2:
                            print("[checkpoint] 重跑验证集失败（不影响测试集）：", _e2)
                else:
                    print("[checkpoint] 未找到 best_model_*.pt，使用训练结束时的权重")
            except Exception as _e:
                print("[checkpoint] 加载最优权重失败，回退到训练结束时的权重：", _e)

    if config.log_tensorboard:
        test_loss = evaluator.state.metrics["loss"]
        tb_logger.writer.add_hparams(config, {"hparam/test_loss": test_loss})
        tb_logger.close()
    if config.write_predictions and classification:
        net.eval()
        f = open(
            os.path.join(config.output_dir, "prediction_results_test_set.csv"),
            "w",
        )
        f.write("id,target,prediction\n")
        targets = []
        predictions = []

        with torch.no_grad():
            ids = test_loader.dataset.ids
            for dat, id in zip(test_loader, ids):
                # 用prepare_batch处理，得到FusionInput对象
                model_input, target = prepare_batch(dat)
                out_data = net(model_input)  # 直接传FusionInput
                
                # 原有的标准化和输出逻辑保留
                out_data = out_data.cpu().numpy().tolist()
                if config.standard_scalar_and_pca:
                    sc = pk.load(open("sc.pkl", "rb"))
                    out_data = list(sc.transform(np.array(out_data).reshape(1, -1))[0])
                target = target.cpu().numpy().flatten().tolist()
                info = {"id": id, "target": target, "predictions": out_data}
                mem.append(info)
        '''
        with torch.no_grad():
            ids = test_loader.dataset.ids  # [test_loader.dataset.indices]
            for dat, id in zip(test_loader, ids):
                g, lg, target = dat
                out_data = net([g.to(device), lg.to(device)])
                # out_data = torch.exp(out_data.cpu())
                top_p, top_class = torch.topk(torch.exp(out_data), k=1)
                target = int(target.cpu().numpy().flatten().tolist()[0])

                f.write("%s, %d, %d\n" % (id, (target), (top_class)))
                targets.append(target)
                predictions.append(
                    top_class.cpu().numpy().flatten().tolist()[0]
                )'''
        f.close()
        from sklearn.metrics import roc_auc_score

        print("predictions", predictions)
        print("targets", targets)
        print(
            "Test ROCAUC:",
            roc_auc_score(np.array(targets), np.array(predictions)),
        )

    if (
        config.write_predictions
        and not classification
        and config.model.output_features > 1
    ):
        net.eval()
        mem = []

        with torch.no_grad():
            ids = test_loader.dataset.ids
            for dat, id in zip(test_loader, ids):
                # 用prepare_batch处理，得到FusionInput对象
                model_input, target = prepare_batch(dat)
                out_data = net(model_input)  # 直接传FusionInput
                
                # 原有的标准化和输出逻辑保留
                out_data = out_data.cpu().numpy().tolist()
                if config.standard_scalar_and_pca:
                    sc = pk.load(open("sc.pkl", "rb"))
                    out_data = list(sc.transform(np.array(out_data).reshape(1, -1))[0])
                target = target.cpu().numpy().flatten().tolist()
                info = {"id": id, "target": target, "predictions": out_data}
                mem.append(info)

        
                
        dumpjson(
            filename=os.path.join(
                config.output_dir, "multi_out_predictions.json"
            ),
            data=mem,
        )


    import os
    abs_path = os.path.abspath(config.output_dir)
    print("\n" + "!"*50)
    print(f"🔍 [1] 正在检查是否满足写入条件...")
    print(f"   -> config.write_predictions: {config.write_predictions}")
    print(f"   -> classification: {classification}")
    print(f"   -> config.model.output_features: {config.model.output_features}")
    
    should_run = (
        config.write_predictions 
        and not classification 
        and config.model.output_features == 1
    )
    print(f"🔍 [2] 判断结果: {'✅ 满足，准备写入' if should_run else '❌ 不满足，被跳过'}")
    
    print(f"🔍 [3] 文件应该存放在绝对路径: \n   -> {abs_path}")
    print("!"*50 + "\n")
    # ================= 侦探代码结束 =================


    if (
        config.write_predictions
        and not classification
        and config.model.output_features == 1
    ):
        net.eval()
        
        # 1. 准备容器
        targets = []
        predictions = []
        ids_list = [] # 用来收集ID

        print("正在生成测试集预测结果 (prediction_results_test_set.csv)...")

        with torch.no_grad():
            # 尝试获取 dataset 的所有 ID
            dataset_ids = test_loader.dataset.ids if hasattr(test_loader.dataset, 'ids') else None
            current_idx = 0

            for idx, dat in enumerate(test_loader):
                # 务必加上 device=device
                model_input, target = prepare_batch(dat, device=device)
                out_data = net(model_input)

                # 统一还原到原始量纲：
                #   * 修复 link='log' 时被重复取 exp 的历史 bug；
                #   * log_target=True 时把 log1p 空间的预测/标签用 expm1 还原。
                out_data = _to_original_scale(out_data, config, net)
                target = _to_original_scale(target, config, net)

                # 转为 Numpy 并展平
                out_data_np = out_data.cpu().numpy().flatten()
                target_np = target.cpu().numpy().flatten()
                
                # 收集数据
                predictions.extend(out_data_np.tolist())
                targets.extend(target_np.tolist())
                
                # 收集 ID (确保 ID 和数据对齐)
                batch_len = len(out_data_np)
                if dataset_ids is not None:
                    # 根据索引切片获取 ID
                    ids_list.extend(dataset_ids[current_idx : current_idx + batch_len])
                else:
                    # 如果没有 ID，用数字占位
                    ids_list.extend([str(i) for i in range(current_idx, current_idx + batch_len)])
                
                current_idx += batch_len

        # 2. 写入文件
        csv_path = os.path.join(config.output_dir, "prediction_results_test_set.csv")
        try:
            with open(csv_path, "w", encoding='utf-8') as f:
                f.write("id,target,prediction\n") # 写表头
                
                # 循环写入每一行
                for i in range(len(targets)):
                    # 确保 i 不会越界 (防呆)
                    curr_id = ids_list[i] if i < len(ids_list) else str(i)
                    line = f"{curr_id},{targets[i]},{predictions[i]}\n"
                    f.write(line)
            print(f"成功写入文件: {csv_path}")
        except Exception as e:
            print(f"写入文件失败: {e}")

        # 3. 计算并打印 MAE
        targets_np = np.array(targets, dtype="float")
        predictions_np = np.array(predictions, dtype="float")

        if targets_np.shape != predictions_np.shape:
            min_len = min(len(targets_np), len(predictions_np))
            targets_np = targets_np[:min_len]
            predictions_np = predictions_np[:min_len]

        # 注意：这里去掉了 * std_train，因为 std_train 是 1.0
        mae = mean_absolute_error(targets_np, predictions_np)
        print("Final Test MAE (calculated after loop):", mae)

        # 统一指标：MAE / R² / RMSLE / std比 / 标定斜率 / Spearman / Recall@K + 常量基线
        try:
            test_metrics = compute_metrics(
                targets_np, predictions_np, k_values=config.recall_k_values
            )
            print("[指标] test: " + format_metrics(test_metrics, config.recall_k_values))
            if not test_metrics.get("beats_const", 1.0):
                print(
                    "⚠ 注意：模型 MAE 差于【常量预测基线】"
                    f"（{test_metrics['mae']:.3f} vs {test_metrics['const_mae']:.3f}）"
                )
            if test_metrics.get("std_ratio", 1.0) < 0.5:
                print(
                    f"⚠ 注意：预测值标准差只有真实值的 "
                    f"{test_metrics['std_ratio'] * 100:.1f}%（方差坍缩）"
                )
        except Exception as _exp:
            print("指标计算失败:", _exp)

    # 模块 2: 生成"验证集"预测结果
    # 说明（重要）：history["EOS"] 来自挂在 evaluator 上的 EpochOutputStore，而 evaluator
    # 跑的是 val_loader —— 所以这里得到的是【验证集】的逐样本预测，而不是训练集。
    # 旧实现每个 batch 只取第 1 个样本（pred_flat[0]），文件里因此只有 ~7 行；
    # 现修正为展开整个 batch，并还原到原始量纲（log_target 时用 expm1）。
    if config.store_outputs and not classification:
        x = []
        y = []
        if "EOS" in history:
            for item in history["EOS"]:
                pred_t = _to_original_scale(item[0].detach(), config, net)
                targ_t = _to_original_scale(item[1].detach(), config, net)
                x.extend(pred_t.cpu().numpy().flatten().tolist())
                y.extend(targ_t.cpu().numpy().flatten().tolist())

            x = np.array(x, dtype="float").flatten()
            y = np.array(y, dtype="float").flatten()

            val_csv_path = os.path.join(config.output_dir, "prediction_results_val_set.csv")
            legacy_path = os.path.join(
                config.output_dir, "prediction_results_train_set.csv"
            )
            try:
                for path in (val_csv_path, legacy_path):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("target,prediction\n")
                        for t_i, p_i in zip(y, x):
                            f.write(f"{t_i},{p_i}\n")
                print(
                    f"成功写入验证集预测结果（{len(x)} 行，逐样本）: {val_csv_path}\n"
                    f"    （prediction_results_train_set.csv 内容已同步修正：它其实是验证集）"
                )
            except Exception as e:
                print(f"写入验证集文件失败: {e}")
        else:
            print("警告: history['EOS'] 为空，跳过验证集结果写入。")

    # ========= 新增：召回率相关历史写入 history 并落盘 =========
    if loss_history["mse"]:
        history["loss_components"] = loss_history
        dumpjson(
            filename=os.path.join(config.output_dir, "history_loss_components.json"),
            data=loss_history,
        )
    if recall_history:
        history["validation_recall"] = recall_history
        dumpjson(
            filename=os.path.join(config.output_dir, "history_recall.json"),
            data=recall_history,
        )

    return history


