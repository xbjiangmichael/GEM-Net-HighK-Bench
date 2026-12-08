"""Helper function for high-throughput GNN trainings."""
"""Implementation based on the template of ALIGNN."""
# ---- 关闭 cuBLAS 非确定性告警（必须在 import torch 之前设置）----
import os as _os

_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import time
from train import train_dgl


plt.switch_backend("agg")


def train_prop_model(
    prop="target",
    dataset="data/highk_bench.json",
    write_predictions=True,
    name="pygatt",  # 新增：支持"fusion_model"
    save_dataloader=False,
    train_ratio=None,
    classification_threshold=None,
    val_ratio=None,
    test_ratio=None,
    learning_rate=0.01,
    batch_size=None,
    scheduler=None,
    n_epochs=None,
    id_tag=None,
    num_workers=None,
    weight_decay=None,
    edge_input_features=None,
    triplet_input_features=None,
    embedding_features=None,
    hidden_features=None,
    output_features=None,
    random_seed=None,
    n_early_stopping=None,
    cutoff=None,
    max_neighbors=None,
    matrix_input=False,
    pyg_input=False,
    use_lattice=False,
    use_angle=False,
    output_dir=None,
    neighbor_strategy="k-nearest",
    test_only=True,
    use_save=False,  
    mp_id_list=None,
    file_name=None,
    atom_features="cgcnn",
    # 新增：融合模型和任务相关参数
    task="regression",  # 任务类型：regression/classification
    link="identity",   # 回归链接函数：identity/log/logit
    fusion_method="concat",  # 融合策略：concat | add | attention（真正的交叉注意力）
    fusion_dim=256,     # 融合后特征维度
    fusion_heads=8,     # 交叉注意力头数（论文 4.2.2 为 8 头）
    electron_model_dim=128,  # 电子编码器维度
    electron_n_heads=4,      # 电子编码器注意力头数
    electron_n_layers=3,     # 电子编码器层数
    electron_max_atoms=15,   # 电子编码器最大原子数
    electronic_features_to_use=None,
    # 新增：损失函数与 Recall@K 相关配置
    criterion="mse",  # "mse"(默认, 行为与原来完全一致) | "combined_recall" | "l1"
    k_ratio=0.1,  # 组合损失：batch 内正样本比例(真实值前 K%)
    tau=1.0,  # 组合损失：softmax 温度
    lambda_recall=0.1,  # 组合损失：召回项权重 λ，total = MSE + λ × Recall@K
    normalize_mse=False,  # 组合损失：是否用目标方差归一化 MSE 使两项量级可比
    eval_recall_at_k=None,  # None=自动(combined_recall时开) / False=关闭 / True=强制开
    recall_eval_every=1,  # 每 N 个 epoch 评估一次 Recall@K（1=每个 epoch）
    recall_k_values=None,  # 评估用的 K 列表，默认 (0.1, 0.2, 0.3)
    # 新增：解决"预测值被压缩(方差坍缩)"的两个开关
    lambda_var=0.0,  # 防坍缩正则权重：(std(pred)/std(y) − 1)²，建议 0.1~1.0
    log_target=False,  # True: 标签先做 log1p 变换再训练（跨数量级目标推荐）
    checkpoint_metric="neg_mae",  # 早停/最优权重指标（越大越好，如 neg_mae_log）
    store_outputs=True,  # 是否保存 history/验证集预测（关闭后 Recall@K 需单独跑一遍）
    # 新增：电子特征 padding 处理口径（修复池化被 padding 稀释的缺陷）
    electronic_norm="masked",  # "masked"(推荐) | "legacy"(旧行为，用于复现旧结果)
    prediction_min=None,  # 预测值下界，如 0.0（None=不裁剪；log_target 下建议设为 0.0）
    write_checkpoint=True,  # 是否保存 checkpoint/最优权重（筛选实验可关掉省磁盘）
    # 新增：方法级开关
    physics_baseline=True,  # 物理先验基线（Penn 模型 + BEC）残差学习（需配合 log_target=True）
    physics_prior_log_eps=2.7,  # 物理基线偏置初值 ≈ log1p(介电常数中位数 14.4)
    elec_injection=True,  # 电子逐原子表征 → 节点偏置，注入周期性图注意力的消息传递
    # 新增：稳定性与最终评估
    prediction_max=None,  # 预测值上界，如 1200.0（None=不裁剪；治 log 空间输出的偶发爆炸）
    grad_clip_norm=None,  # 梯度裁剪 max_norm，建议 1.0（None=关闭）
    use_best_checkpoint_for_test=False,  # 用"最优 checkpoint"而非最后 epoch 出测试结果
    # 新增：高值区加权采样（长尾数据里让高介电常数样本获得更多梯度）
    high_value_sampling=False,
    high_value_threshold=50.0,  # 真实值 ≥ 该阈值的样本被加权
    high_value_weight=3.0,  # 加权倍数
    # 新增：目标变换（⑤ 同方差化）与损失形态
    target_transform="none",  # "none" | "log1p" | "boxcox"
    boxcox_lambda=None,  # None=在训练集上自动拟合 λ
    base_loss="mse",  # "mse" | "huber"（Huber 抑制极端样本把预测拉飞）
    huber_delta=0.3,
    # 新增：④ 多任务辅助（从融合表征重建电子特征向量，跨模态对齐）
    aux_task=False,
    lambda_aux=0.1,
    # 新增：③ 两阶段训练（主训练结束后冻结编码器、只微调预测头）
    head_finetune_epochs=0,
    head_finetune_lr=2e-4,
    # 新增：调度器
    pct_start=None,  # None=保持默认 0.3
):
    """Train models for a dataset and a property (支持融合模型)."""
    if scheduler is None:
        scheduler = "onecycle"
    if batch_size is None:
        batch_size = 64
    if n_epochs is None:
        n_epochs = 500
    if num_workers is None:
        num_workers = 10
    
    # 基础配置
    config = {
        "dataset": dataset,
        "target": prop,
        "epochs": n_epochs,
        "batch_size": batch_size,
        "weight_decay": 1e-05 if weight_decay is None else weight_decay,
        "learning_rate": learning_rate,
        "criterion": criterion,
        # ---- Recall@K 组合损失超参数（仅 criterion="combined_recall" 时生效）----
        "k_ratio": k_ratio,
        "tau": tau,
        "lambda_recall": lambda_recall,
        "normalize_mse": normalize_mse,
        # None=自动（train.py 里按 criterion 判断）；False=强制关闭；True=强制开启
        "eval_recall_at_k": eval_recall_at_k,
        "recall_eval_every": recall_eval_every,
        "recall_k_values": (
            [0.1, 0.2, 0.3] if recall_k_values is None else list(recall_k_values)
        ),
        # ---- 预测值坍缩（方差收缩）相关 ----
        "lambda_var": lambda_var,
        "log_target": log_target,
        "checkpoint_metric": checkpoint_metric,
        "store_outputs": store_outputs,
        "electronic_norm": electronic_norm,
        "prediction_min": prediction_min,
        "prediction_max": prediction_max,
        "grad_clip_norm": grad_clip_norm,
        "use_best_checkpoint_for_test": use_best_checkpoint_for_test,
        "high_value_sampling": high_value_sampling,
        "high_value_threshold": high_value_threshold,
        "high_value_weight": high_value_weight,
        # ---- 目标变换 / 损失形态 / 多任务 / 两阶段 / 调度器 ----
        "target_transform": target_transform,
        "boxcox_lambda": boxcox_lambda,
        "base_loss": base_loss,
        "huber_delta": huber_delta,
        "aux_task": aux_task,
        "lambda_aux": lambda_aux,
        "head_finetune_epochs": head_finetune_epochs,
        "head_finetune_lr": head_finetune_lr,
        "write_checkpoint": write_checkpoint,
        "optimizer": "adamw",
        "scheduler": scheduler,        "save_dataloader": save_dataloader,
        "pin_memory": False,
        "write_predictions": write_predictions,
        "num_workers": num_workers,
        "classification_threshold": classification_threshold,
        "atom_features": atom_features,
        "task": task,  # 新增：任务类型
        "link": link,  # 新增：链接函数
        "model": {
            "name": name,
        },
    }

    # 模型配置：区分单模型和融合模型
    if name == "fusion_model":
        # 融合模型专属配置
        config["model"] = {
            "name": "fusion_model",
            "fusion_method": fusion_method,
            "fusion_dim": fusion_dim,
            "fusion_heads": fusion_heads,
            # Matformer子模型配置
            "matformer_config": {
                "name": "matformer",
                "use_angle": use_angle,
            },
            # 电子编码器子模型配置
            "electronic_config": {
                "name": "electronic_encoder",
                "model_dim": electron_model_dim,
                "n_heads": electron_n_heads,
                "n_layers": electron_n_layers,
                "max_atoms": electron_max_atoms,
                "features_to_use": electronic_features_to_use,
            },
            
            "output_features": 1 , # 若为多输出，改为实际维度,
            # ---- 方法级开关：物理先验基线残差学习 + 电子语境注入消息传递 ----
            "physics_baseline": physics_baseline,
            "physics_prior_log_eps": physics_prior_log_eps,
            "elec_injection": elec_injection,
            # ---- ④ 多任务辅助（模型侧）----
            "aux_task": aux_task,
        }
        if pct_start is not None:
            config["pct_start"] = pct_start

        # 强制开启PyG输入和晶格使用（融合模型依赖）
        config["pyg_input"] = True
        config["use_lattice"] = True
    else:
        # 原有单模型配置
        config["model"] = {
            "name": name,
            "use_angle": use_angle,
        }

    # 补充通用参数
    if n_early_stopping is not None:
        config["n_early_stopping"] = n_early_stopping
    if cutoff is not None:
        config["cutoff"] = cutoff
    if max_neighbors is not None:
        config["max_neighbors"] = max_neighbors
    if edge_input_features is not None:
        config["model"]["edge_input_features"] = edge_input_features
    if hidden_features is not None:
        config["model"]["hidden_features"] = hidden_features
    if embedding_features is not None:
        config["model"]["embedding_features"] = embedding_features
    if output_features is not None:
        # 融合模型的输出维度在顶层配置
        if name == "fusion_model":
            config["model"]["output_features"] = output_features
        else:
            config["model"]["output_features"] = output_features
    if random_seed is not None:
        config["random_seed"] = random_seed
    if file_name is not None:
        config["filename"] = file_name
    config["matrix_input"] = matrix_input
    config["pyg_input"] = pyg_input
    config["use_lattice"] = use_lattice
    config["use_angle"] = use_angle
    config["neighbor_strategy"] = neighbor_strategy
    if output_dir is not None:
        config["output_dir"] = output_dir
    if id_tag is not None:
        config["id_tag"] = id_tag
    if train_ratio is not None:
        config["train_ratio"] = train_ratio
        config["val_ratio"] = val_ratio
        config["test_ratio"] = test_ratio

    # 数据集特定配置
    if dataset == "jv_3d":
        config["num_workers"] = 4
        config["pin_memory"] = False

    # 自定义数据集配置（适配融合模型）
    if dataset == "my_dataset":
        config["id_tag"] = "jid"
        config["num_workers"] = 0  # 本地调试用
        config["pin_memory"] = False
        if "train_ratio" not in config:
            config["train_ratio"] = 0.8
            config["val_ratio"] = 0.1
            config["test_ratio"] = 0.1
        config["cutoff"] = 8.0
        config["max_neighbors"] = 12
        # 输出特征数（融合模型在model.output_features，单模型在model.output_features）
        if name == "fusion_model":
            config["model"]["output_features"] = 1
        else:
            config["model"]["output_features"] = 1

    # 训练/测试执行
    if test_only:
        t1 = time.time()
        result = train_dgl(config, test_only=test_only, use_save=use_save, mp_id_list=mp_id_list)
        t2 = time.time()
        print(f"Test MAE: {result}" if task == "regression" else f"Test ROC AUC: {result}")
        print(f"Total time: {t2 - t1:.2f}s")
    else:
        t1 = time.time()
        result = train_dgl(config, use_save=use_save, mp_id_list=mp_id_list)
        t2 = time.time()
        print("Train metrics:", result["train"])
        print("Validation metrics:", result["validation"])
        print(f"Total time: {t2 - t1:.2f}s")
        print()
        print()
        print()

if __name__ == "__main__":
    # ============================================================================
    # 【推荐配置 v1】修复"预测值被过度压缩（方差坍缩）"后的最优参数组合
    #
    # 依据（见 `代码改动总说明_给导师.md` 与 `修复说明_预测值压缩.md`）：
    #   1) electronic_norm="masked"（默认）：
    #      修复电子特征 padding 污染。旧口径下池化能量 89.9% 来自 padding，
    #      编码器实际只学到"原子个数"；修复后实现 padding 不变性（误差 1.8e-7）。
    #   2) log_target=True：
    #      在 log1p 空间训练。介电常数跨 1.57~1176（2.7% 的样本占 85.7% 方差），
    #      原始量纲上的 MSE 会被极少数高值样本主导 → 模型塌向中位数。
    #      【主修复】受控实验：RMSLE 0.900→0.311，R²(log) −1.395→0.665。
    #   3) normalize_mse=False（务必保持）：
    #      A/B 实测它会把 std比 从 0.98 压到 0.19（回归梯度被削弱约 3 个数量级）。
    #   4) lambda_var=0.1：
    #      防坍缩正则 (std(pred)/std(y)−1)²，把线性 std比 从 0.42 拉到 0.72，
    #      且 log 空间标定斜率最好；对 MAE/RMSLE 的代价很小。
    #   5) n_epochs=150：
    #      OneCycle 完整跑完（500 epoch 时预热期长达 150 epoch，且会被 early-stop
    #      截断在 LR 峰值附近，模型处于高 LR 噪声状态）。
    #   6) num_workers=0：
    #      实测每 epoch 从约 109 秒降到约 10.4 秒（Windows 下多进程 DataLoader
    #      每个 epoch 都要重新 spawn worker 并重新序列化整个 PyG 数据集）。
    #   7) 评估：R²(log) / RMSLE / 斜率log 为主指标（对数正态目标的正确口径），
    #      线性 MAE 仅作辅助，且所有表格都要带"常量预测基线"行。
    # ============================================================================
    train_prop_model(
        dataset=r"数据/01_训练用数据集/JARVIS-ECP_四特征_4253.json",            # JARVIS-ECP 数据文件
        prop="target",
        id_tag="jid",
        name="fusion_model",
        task="regression",
        link="identity",                       # 注意：不要与 log_target 同时用 link="log"
        # ========== 核心超参数 ==========
        learning_rate=0.001,
        batch_size=64,
        n_epochs=200,                          # 与上次好结果一致
        weight_decay=1e-5,
        scheduler="onecycle",
        #n_early_stopping=50,
        # ========== 电子特征（论文描述的 8 维；其中 elastic 两维在当前数据里恒为 0）==========
        electronic_features_to_use=[
            # "fermi",
            # "Born effective charges",
            # "elastic_tensor",
            "band_gap",
        ],
        electron_max_atoms=31,
        electronic_norm="masked",              # 修复 padding 污染（默认值，显式写出）
        # ========== 模型结构 ==========
        fusion_method="attention",
        fusion_dim=256,
        electron_model_dim=128,
        electron_n_heads=4,
        electron_n_layers=3,
        # ========== 方法级新增（对应论文 4.2.2 的"显式物理约束注入"）==========
        #   ① elec_injection：电子编码器的逐原子输出 → 节点偏置 → 注入周期性图注意力的
        #      消息传递过程（此前电子特征只在末端与几何向量做门控相加，并未进入消息传递）
        #   ② physics_baseline：用 Penn 模型 ε∝Eg^-2 与 BEC 离子极化驱动力构造 log 空间
        #      物理基线，网络只学"对数残差"（physics-informed residual learning）
        elec_injection=True,
        physics_baseline=True,
        physics_prior_log_eps=2.7,             # ≈ log1p(介电常数中位数 14.4)
        # ========== 损失：MSE + λ_recall×Recall@K + λ_var×防坍缩 ==========
        criterion="combined_recall",
        k_ratio=0.1,
        lambda_recall=0.25,
        normalize_mse=False,                   # 务必 False（A/B 证明 True 会导致坍缩）
        tau=1.0,
        lambda_var=0.1,                        # 与上次好结果一致
        base_loss="mse",                       # 回退：Huber(δ=0.3) 会把预测压成平线
        huber_delta=0.3,
        # ========== 目标变换与预测后处理 ==========
        target_transform="log1p",              # 回退到已验证的对数目标
        boxcox_lambda=None,
        log_target=True,
        prediction_min=0.0,
        prediction_max=1200.0,                 # 只治爆炸，不影响正常预测
        checkpoint_metric="neg_mae",
        # ========== ③④ 本轮新增项：默认关闭（未验证，避免再次翻车）==========
        aux_task=False,
        lambda_aux=0.1,
        head_finetune_epochs=0,
        head_finetune_lr=2e-4,
        # ========== 稳定性与最终评估 ==========
        grad_clip_norm=1.0,
        use_best_checkpoint_for_test=True,
        # ========== 高值区加权采样：与上次好结果一致（开启）==========
        high_value_sampling=True,
        high_value_threshold=30.0,
        high_value_weight=6.0,
        # ========== 调度器：与上次好结果一致（预热 30%）==========
        pct_start=0.3,
        # ========== 训练/评估 IO ==========
        output_dir="./matformer_only_bandgap",     # 本次基线输出目录
        test_only=False,
        save_dataloader=False,
        use_save=False,
        num_workers=0,                         # 关键：Windows 下比 10 快约 10 倍
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        atom_features="cgcnn",
        use_lattice=False,
        pyg_input=False,
        eval_recall_at_k=True,                 # 复用 evaluator 缓存，几乎零开销
    )
