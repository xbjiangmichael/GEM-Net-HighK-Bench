"""Implementation based on the template of ALIGNN."""


def _SAFE_ECFG(config):
    """融合模型才有 electronic_config；纯 Matformer 时返回一个带默认值的占位对象。"""
    cfg = getattr(getattr(config, "model", None), "electronic_config", None)
    if cfg is not None:
        return cfg
    class _Default:
        max_atoms = 31
        model_dim = 128
        n_heads = 4
        n_layers = 3
        features_to_use = []
    return _Default()


import random
from pathlib import Path
from typing import Optional
import torch 

# from typing import Dict, List, Optional, Set, Tuple
from typing import Union, Optional,Dict,Any  # 确保已有该导入
import os
import torch
import numpy as np
import pandas as pd
from jarvis.core.atoms import Atoms
from graphs import PygGraph, PygStructureDataset
#
from jarvis.db.figshare import data as jdata
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import math
from jarvis.db.jsonutils import dumpjson

# from sklearn.pipeline import Pipeline
import pickle as pk

from sklearn.preprocessing import StandardScaler
from electronic_processor import ElectronicFeatureProcessor, ElectronicEncoderConfig
from config import TrainingConfig,FusionModelConfig  # 能获取配
from graphs import prepare_pyg_batch, prepare_pyg_line_graph_batch

import dgl


import logger
import logging

# 2. 配置日志器（确保全局唯一，避免重复配置）
# 全局
# ，避免重复配
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # 设置日志级别（INFO及以上会被输出）

# 3. 配置日志格式（可选，让日志更易
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# 4. 添加控制台输出（避免日志只存文件不打印）
# 文件不打印）
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
if not logger.handlers:  # 防止重复添加处理器
    logger.addHandler(console_handler)
# use pandas progress_apply
tqdm.pandas()


def load_dataset(
    name: str = "data/highk_bench.json",
    target=None,
    limit: Optional[int] = None,
    classification_threshold: Optional[float] = None,
):
    # 加载自己的DataFrame（替换为你的数据路径和读取逻辑）
    import json
    import pandas as pd
    with open(name, "r", encoding="utf-8") as f:
        data = [json.load(f)]  # 多样本时调整读取方式
    d = pd.DataFrame(data)
    # 重命名字段以匹配代码预期（如target列名、id列名）
    d = d.rename(columns={"target": target, "id": "jid"})
    
    # 以下为原逻辑（过滤无效分类转换等
    filtered = []
    for _, row in d.iterrows():
        if row[target] != "na" and not math.isnan(row[target]):
            if classification_threshold is not None:
                row[target] = 1 if row[target] > classification_threshold else 0
            filtered.append(row)
    d = pd.DataFrame(filtered)
    if limit is not None:
        d = d[:limit]
    return d




def mean_absolute_deviation(data, axis=None):
    """Get Mean absolute deviation."""
    return np.mean(np.absolute(data - np.mean(data, axis)), axis)



def load_pyg_graphs(
    df: pd.DataFrame,
    name: str = "data/highk_bench.json",
    neighbor_strategy: str = "k-nearest",
    cutoff: float = 8,
    max_neighbors: int = 12,
    cachedir: Optional[Path] = None,
    use_canonize: bool = False,
    use_lattice: bool = False,
    use_angle: bool = False,
):
    """Construct crystal graphs.

    Load only atomic number node features
    and bond displacement vector edge features.

    Resulting graphs have scheme e.g.
    ```
    Graph(num_nodes=12, num_edges=156,
          ndata_schemes={'atom_features': Scheme(shape=(1,)}
          edata_schemes={'r': Scheme(shape=(3,)})
    ```
    """

    def atoms_to_graph(atoms):
        """Convert structure dict to DGLGraph."""
        structure = Atoms.from_dict(atoms)
        return PygGraph.atom_dgl_multigraph(
            structure,
            neighbor_strategy=neighbor_strategy,
            cutoff=cutoff,
            atom_features="atomic_number",
            max_neighbors=max_neighbors,
            compute_line_graph=False,
            use_canonize=use_canonize,
            use_lattice=use_lattice,
            use_angle=use_angle,
        )

    graphs = df["atoms"].progress_apply(atoms_to_graph).values

    return graphs


def get_id_train_val_test(
    total_size=1000,
    split_seed=123,
    train_ratio=None,
    val_ratio=0.1,
    test_ratio=0.1,
    n_train=None,
    n_test=None,
    n_val=None,
    keep_data_order=False,
):
    """Get train, val, test IDs."""
    if (
        train_ratio is None
        and val_ratio is not None
        and test_ratio is not None
    ):
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print("Using rest of the dataset except the test and val sets.")
        else:
            assert train_ratio + val_ratio + test_ratio <= 1
    # indices = list(range(total_size))
    if n_train is None:
        n_train = int(train_ratio * total_size)
    if n_test is None:
        n_test = int(test_ratio * total_size)
    if n_val is None:
        n_val = int(val_ratio * total_size)
    ids = list(np.arange(total_size))
    if not keep_data_order:
        random.seed(split_seed)
        random.shuffle(ids)
    if n_train + n_val + n_test > total_size:
        raise ValueError(
            "Check total number of samples.",
            n_train + n_val + n_test,
            ">",
            total_size,
        )

    id_train = ids[:n_train]
    id_val = ids[-(n_val + n_test) : -n_test]  # noqa:E203
    id_test = ids[-n_test:]
    return id_train, id_val, id_test


def get_torch_dataset(
    dataset=[],
    id_tag="jid",
    target="",
    neighbor_strategy="",
    atom_features="",
    use_canonize="",
    name="",
    line_graph="",
    cutoff=8.0,
    max_neighbors=12,
    classification=False,
    output_dir=".",
    tmp_name="dataset",
):
    """Get Torch Dataset."""
    df = pd.DataFrame(dataset)
    # print("df", df)
    vals = df[target].values
    if target == "shear modulus" or target == "bulk modulus":
        val_list = [vals[i].item() for i in range(len(vals))]
        vals = val_list
    print("data range", np.max(vals), np.min(vals))
    print("data mean and std", np.mean(vals), np.std(vals))
    f = open(os.path.join(output_dir, tmp_name + "_data_range"), "w")
    line = "Max=" + str(np.max(vals)) + "\n"
    f.write(line)
    line = "Min=" + str(np.min(vals)) + "\n"
    f.write(line)
    f.close()

    graphs = load_graphs(
        df,
        name=name,
        neighbor_strategy=neighbor_strategy,
        use_canonize=use_canonize,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
    )

    data = StructureDataset(
        df,
        graphs,
        target=target,
        atom_features=atom_features,
        line_graph=line_graph,
        id_tag=id_tag,
        classification=classification,
    )
    return data

def get_pyg_dataset(
    config: TrainingConfig,
    dataset=[],
    id_tag="jid",
    target="",
    neighbor_strategy="",
    atom_features="",
    use_canonize="",
    name="",
    line_graph="",
    cutoff=8.0,
    max_neighbors=12,
    classification=False,
    output_dir=".",
    tmp_name="dataset",
    use_lattice=False,
    use_angle=False,
    data_from='Jarvis',
    use_save=False,
    mean_train=None,
    std_train=None,
    now=False,  # for test
    is_train=True,  # 新增：标记是否为训练集（仅训练集计算统计量）
    bec_stats=None,
    electronic_features=None,  # 从外部传入的8维电子特征（关键！）
    electronic_masks=None,     # 从外部传入的掩码（关键！）
    max_atoms: int = 31,       # 与config同步，默认31
    log_target: bool = False,  # 新增：标签是否做 log1p 变换（跨数量级目标推荐）
    target_transform: str = "none",  # 新增：none / log1p / boxcox（同方差化）
    boxcox_lambda: float = 0.0,  # 新增：Box-Cox 的 λ（训练集拟合）
):
    """Get pyg Dataset with electronic features support."""
    df = pd.DataFrame(dataset)
    
    # 处理值（原有逻辑保留
    vals = df[target].values
    if target in ["shear modulus", "bulk modulus"]:
        val_list = [vals[i].item() for i in range(len(vals))]
        vals = val_list

    #图数存路径（原有逻辑保留
    if now:
        graph_save_dir = os.path.join("./saved_data", f"{tmp_name}_test_graph_angle")
        os.makedirs(graph_save_dir, exist_ok=True)
        output_dir_graph = os.path.join(graph_save_dir, "graphs.pkl")
    else:
        output_dir_graph = None

    print("data range", np.max(vals), np.min(vals))

    # 加载或生成结构特征图（原有辑保留
    if now:
        if not os.path.exists(output_dir_graph):
            graphs = load_pyg_graphs(
                df,
                name=name,
                neighbor_strategy=neighbor_strategy,
                use_canonize=use_canonize,
                cutoff=cutoff,
                max_neighbors=max_neighbors,
                use_lattice=use_lattice,
                use_angle=use_angle,
            )
            with open(output_dir_graph, 'wb') as pf:
                pk.dump(graphs, pf)
            print('save graphs to ', output_dir_graph)
        else:
            print('loading graphs from ', output_dir_graph)
            with open(output_dir_graph, 'rb') as pf:
                graphs = pk.load(pf)
    else:
        print('graphs not saved')
        graphs = load_pyg_graphs(
            df,
            name=name,
            neighbor_strategy=neighbor_strategy,
            use_canonize=use_canonize,
            cutoff=cutoff,
            max_neighbors=max_neighbors,
            use_lattice=use_lattice,
            use_angle=use_angle,
        )
    from collections import defaultdict

    if is_train and bec_stats is None:
        bec_stats = defaultdict(dict)
        bec_counts = []
        all_traces = []
        all_ranks = []
        
        for sample in dataset:
            sample_id = sample.get(id_tag, "未知ID")
            try:
                # 提取BEC数据并算统计量（原有辑
                becs_3d = sample["electronic_features_raw"]["Born effective charges"]
                becs_3d = np.array(becs_3d, dtype=np.float32)
                
                if becs_3d.ndim != 3:
                    print(f"样本{sample_id}的BEC结构异常：{becs_3d.ndim}D（应为3D），跳过")
                    continue
                
                # 统当前样本的BEC数量（原子数
                num_bec = becs_3d.shape[0]
                bec_counts.append(num_bec)
                
                # 计算每个BEC的迹和秩，收集到全局列表
                for bec in becs_3d:
                    trace = np.trace(bec)
                    rank = np.linalg.matrix_rank(bec)
                    all_traces.append(trace)
                    all_ranks.append(rank)
            
            except Exception as e:
                print(f"样本{sample_id}计算BEC统计量失败：{e}，跳过")
                continue
        
        # 计算BEC全局统量（供后充使
        if bec_counts:
            bec_stats["mean_count"] = np.mean(bec_counts)
            bec_stats["std_count"] = np.std(bec_counts)
        if all_traces:
            bec_stats["mean_trace"] = np.mean(all_traces)
            bec_stats["std_trace"] = np.std(all_traces)
        if all_ranks:
            bec_stats["mean_rank"] = np.mean(all_ranks)
        print(f"训练集BEC统计量计算完成：{dict(bec_stats)}")
    else:
        print(f"复用训练集BEC统计量：{dict(bec_stats) if bec_stats else '无'}")



    # --------------------------
    # 仅保留电子特征标准化逻辑（基于传入的8维特征）
    # --------------------------
    if electronic_features is not None:
        # 1. 从配置中获取启用的电子特征列表（与config.py保持一致）
        if isinstance(config.model, FusionModelConfig):
            features_to_use = _SAFE_ECFG(config).features_to_use
        else:
            features_to_use = []
            print("警告：非融合模型传入电子特征，可能无")

        # 2. 动态计算预期的每原子特征维度（与electronic_processor.py逻辑同步）
        bec_dim = 4 if "Born effective charges" in features_to_use else 0
        elastic_dim = 2 if "elastic_tensor" in features_to_use else 0
        band_gap_dim = 1 if "band_gap" in features_to_use else 0
        fermi_dim = 1 if "fermi" in features_to_use else 0
        expected_dim = bec_dim + elastic_dim + band_gap_dim + fermi_dim

        # 3. 验证传入的电子特征维度合法
        assert electronic_features.ndim == 3, \
            f"电子特征需为3维（样本数, max_atoms, 特征维数），实际为{electronic_features.ndim}维"
        assert electronic_features.shape[2] == expected_dim, \
            f"电子特征每原子维度不匹配：配置特征{features_to_use}需{expected_dim}维，实际为{electronic_features.shape[2]}维"
        assert electronic_features.shape[1] == max_atoms, \
            f"电子特征原子数不匹配：配置max_atoms={max_atoms}，实际为{electronic_features.shape[1]}"





        # ---- 标准化口径：masked（推荐）vs legacy ----
        # 背景：电子特征被 padding 到 max_atoms=31，而本数据集平均约 52% 的位置是 padding。
        #   * legacy：按【原子位置】统计 mean/std（[max_atoms, dim]），padding 会被标准化成
        #     非零常数并主导均值池化（实测池化能量 89.9% 来自 padding）；
        #   * masked：只用真实原子统计【全局】mean/std（[dim]），标准化后把 padding 位置置零，
        #     并把掩码传给编码器做注意力屏蔽 + 掩码均值池化。
        norm_mode = str(getattr(config, "electronic_norm", "masked"))
        masks_t = None
        if electronic_masks is not None:
            masks_t = torch.as_tensor(
                np.asarray(electronic_masks), dtype=electronic_features.dtype
            )
            assert tuple(masks_t.shape) == tuple(electronic_features.shape[:2]), (
                f"电子特征掩码形状应为{tuple(electronic_features.shape[:2])}"
                f"实际{tuple(masks_t.shape)}"
            )
        if norm_mode == "masked" and masks_t is None:
            logger.warning("electronic_norm='masked' 但未提供掩码，自动退回 legacy 口径")
            norm_mode = "legacy"

        if norm_mode == "masked":
            w = masks_t.unsqueeze(-1)  # [N, max_atoms, 1]
            denom = w.sum().clamp(min=1.0)
            mean_path = os.path.join(output_dir, "electronic_mean.npy")
            std_path = os.path.join(output_dir, "electronic_std.npy")
            if is_train and mean_train is None:
                self_electronic_mean = (electronic_features * w).sum(dim=(0, 1)) / denom
                var = (
                    (electronic_features - self_electronic_mean) ** 2 * w
                ).sum(dim=(0, 1)) / denom
                self_electronic_std = torch.sqrt(var) + 1e-8
                os.makedirs(output_dir, exist_ok=True)
                np.save(mean_path, np.asarray(self_electronic_mean))
                np.save(std_path, np.asarray(self_electronic_std))
                print(
                    f"已保存电子特征标准化参数(masked/仅真实原子, 形状[{expected_dim}]) "
                    f"{output_dir}"
                )
            elif not is_train:
                self_electronic_mean = torch.as_tensor(np.load(mean_path))
                self_electronic_std = torch.as_tensor(np.load(std_path))
                assert tuple(self_electronic_mean.shape) == (expected_dim,), (
                    f"masked 模式的标准化参数应为({expected_dim},)，"
                    f"实际{tuple(self_electronic_mean.shape)}"
                    "若该目录由旧版本生成（形状为[max_atoms, dim]），请改用 electronic_norm='legacy'"
                )
                print(f"已加载电子特征标准化参数(masked) from {output_dir}")
            electronic_features = (
                electronic_features - self_electronic_mean
            ) / self_electronic_std
            # 关键：把 padding 位置显式，使其不再携带任何信
            electronic_features = electronic_features * w
        else:
            if is_train and mean_train is None:
                # 计算电子特征的均值和标准差（按 [max_atoms, 特征维数] 维度）
                self_electronic_mean = torch.mean(electronic_features, axis=0)  # 形状 [max_atoms, expected_dim)
                self_electronic_std = torch.std(electronic_features, axis=0) + 1e-8  # 避免除零
                os.makedirs(output_dir, exist_ok=True)
                np.save(os.path.join(output_dir, "electronic_mean.npy"), self_electronic_mean)
                np.save(os.path.join(output_dir, "electronic_std.npy"), self_electronic_std)
                print(f"已保存电子特征标准化参数(legacy){output_dir}，维度：{expected_dim}")
            elif not is_train:
                # 加载集的标准化参
                self_electronic_mean = np.load(os.path.join(output_dir, "electronic_mean.npy"))
                self_electronic_std = np.load(os.path.join(output_dir, "electronic_std.npy"))
                # 验证加载的标准化参数维度匹配当前特征
                assert self_electronic_mean.shape == (max_atoms, expected_dim), \
                    f"标准化参数维度不匹配：{max_atoms}, {expected_dim})，实际{self_electronic_mean.shape}"
                print(f"已加载训练集电子特征标准化参数(legacy) from {output_dir}，维度：{expected_dim}")

            # 应用标准
            electronic_features = (electronic_features - self_electronic_mean) / self_electronic_std
        
        # 新：标准化后再次查并裁剪极值（防标准化后值过大）
        # 标准化后的特征理论上应[-3, 3] 左右准差），
        # 但如果原始值很大或std很小，可能产生极端值
        if torch.any(torch.abs(electronic_features) > 1e4):
            logger.warning(
                f"标准化后的电子特征存在极端值（>1e4），已裁剪。"
                f"标准化后的电子特征存在极端值（>1e4），已裁剪。最大值: {electronic_features.max().item():.2f}, 最小值: {electronic_features.min().item():.2f}"
            )
            electronic_features = torch.clamp(electronic_features, -1e4, 1e4)
    else:
        print("警告：未传入电子特征，将不启用电子分")

    # --------------------------
    # 构建PygStructureDataset（传入正确的8维电子特征）
    # --------------------------
    data = PygStructureDataset(
        electronic_config=getattr(config.model, "electronic_config", None),  # 融合模型才有
        df=df,
        graphs=graphs,  # 确保graphs已正确定义且非None
        target=target,
        atom_features=atom_features,
        line_graph=line_graph,
        id_tag=id_tag,
        classification=classification,
        neighbor_strategy=neighbor_strategy,
        lineControl=True,
        mean_train=mean_train,
        std_train=std_train,
        electronic_features=electronic_features,
        electronic_masks=electronic_masks,
        max_atoms=max_atoms,
        log_target=log_target,  # 新 ：传递 数目标变换开
        target_transform=target_transform,  # 新 ：none / log1p / boxcox
        boxcox_lambda=boxcox_lambda,  # 新 ：Box-Cox λ
        
    )
    # 返回结果
    return data, mean_train, std_train, bec_stats



    
import torch_geometric
def custom_fusion_collate_fn(batch):
    """自定义批量拼接函数：适配PyG图对象的批量处理"""
    from torch_geometric.data import Batch  # 导入PyG的Batch工具

    # 过滤无效样本
    # # 1. 排除__getitem__返回的None（图结构异常样本
    # # 2.样本元素元组（g, lg, lattice, label, sample_id
    # # 3.g是PyG的Data对象（关改：适配PyG类型
    valid_batch = []
    invalid_reasons = []
    for idx, item in enumerate(batch):
        if item is None:
            invalid_reasons.append(f"样本{idx}：图结构异常（__getitem__返回None）")
            continue
        if len(item) != 5:
            invalid_reasons.append(f"样本{idx}：格式错误（预期5元素，实际{len(item)}元素）")
            continue
        # 解包5元素（g是PyG的Data对象）
        g, lg, lattice, label, sample_id = item
        # 关键修改：校验g是否为PyG的Data对象
        if not isinstance(g, torch_geometric.data.Data):
            invalid_reasons.append(f"样本{sample_id}：g不是PyG图（实际类型{type(g)}）")
            continue
        valid_batch.append(item)
    
    if not valid_batch:
        logger.error("批次内所有样本均无效，详细原因：")
        for reason in invalid_reasons:
            logger.error(f"  - {reason}")
        raise ValueError("当前批次中没有有效样本，请根据日志排查数据集")

    # 拆分有效样本
    gs, lgs, lattices, targets, _ = zip(*valid_batch)


    # 检查图节点特征是否有NaN
    for i, g in enumerate(gs):
        if torch.isnan(g.x).any():
            logger.error(f"样本{i}的节点特征（g.x）包含NaN")

    # 关键修改：使用PyG的Batch工具拼接图（替代DGL的dgl.batch）
    batched_g = Batch.from_data_list(gs)  # PyG批量拼接主图 处理线图果线图也是PyG的Data对象
    batched_lg = Batch.from_data_list([lg for lg in lgs if lg is not None]) if lgs[0] is not None else None
    
    # 拼接晶格和标签（保持不变
    batched_lattice = torch.stack(lattices, dim=0)


    batched_target_list = []
    for t in targets:
        if isinstance(t, (list, np.ndarray)):
            # 多维标签按原形状转成 tensor
            batched_target_list.append(torch.tensor(t, dtype=torch.float32))
        elif isinstance(t, torch.Tensor):
            # 已经是 tensor，直接转换为 float
            batched_target_list.append(t.float())
        else:  # 标量标签，保持标量形状，避免额外的尺寸 [1]
            batched_target_list.append(torch.tensor(t, dtype=torch.float32))

    # 堆叠为批次张量：
    # - 标量标

# # 形状 [batch_size]
    # - 多维标

# # 形状 [batch_size, label_dim...]
    batched_target = torch.stack(batched_target_list, dim=0)

    
    # 处理电子特征（确保g有electronic_features属性）
    if hasattr(gs[0], 'electronic_features'):
        batched_electronic = torch.stack(
            [g.electronic_features for g in gs], dim=0
        )
        batched_g.electronic_features = batched_electronic  # 存储到批量图 新：把电子特征掩码[B, max_atoms] 堆叠（PyG 默会沿 dim0 拼成 [B*max_atoms] # 因必须显式覆盖），供电子编码器做注意力屏蔽 + 掩码均池化
    if hasattr(gs[0], 'electronic_mask'):
        batched_g.electronic_mask = torch.stack(
            [g.electronic_mask for g in gs], dim=0
        ).float()

    # 新：物理先验基线特[B, 2]（Penn 模型+ BEC 离子极化项）
    if hasattr(gs[0], 'physics_features'):
        batched_g.physics_features = torch.stack(
            [g.physics_features for g in gs], dim=0
        ).float()

    return batched_g, batched_lg, batched_lattice, batched_target







def get_train_val_loaders(
    #config: Union[TrainingConfig, Dict[str, Any]],  # 新增：接收config参数
    config: TrainingConfig,
    dataset: str = "data/highk_bench.json",
    dataset_array=[],
    custom_df: Optional[pd.DataFrame] = None,
    target: str = "target",
    atom_features: str = "cgcnn",
    neighbor_strategy: str = "k-nearest",
    n_train=None,
    n_val=None,
    n_test=None,
    train_ratio=None,
    val_ratio=0.1,
    test_ratio=0.1,
    batch_size: int = 5,
    standardize: bool = False,
    line_graph: bool = True,
    split_seed: int = 123,
    workers: int = 0,
    pin_memory: bool = True,
    save_dataloader: bool = True,
    filename: str = "sample",
    id_tag: str = "jid",
    use_canonize: bool = False,
    cutoff: float = 8.0,
    max_neighbors: int = 12,
    classification_threshold: Optional[float] = None,
    target_multiplication_factor: Optional[float] = None,
    standard_scalar_and_pca=False,
    keep_data_order=False,
    output_features=1,
    output_dir=None,
    matrix_input=False,
    pyg_input=False,
    use_lattice=False,
    use_angle=False,
    use_save=True,
    mp_id_list=None,
    model_name=None,
    log_target: bool = False,  # 新增：标签是否做 log1p 变换
    # 新增：高值区加权采样（长尾数据里让高介电常数样本获得更多梯度）
    high_value_sampling: bool = False,
    high_value_threshold: float = 50.0,
    high_value_weight: float = 3.0,
    # 新增：目标变换（⑤ 同方差化）：none / log1p / boxcox
    target_transform: str = "none",
    boxcox_lambda=None,  # None=在训练集上自动拟合
):

    
    from electronic_processor import ElectronicFeatureProcessor


    _ecfg = getattr(config.model, "electronic_config", None)
    max_atoms = _ecfg.max_atoms if _ecfg is not None else 31

    """Help function to set up JARVIS train and val dataloaders."""
    # data loading
    mean_train = None
    std_train = None
    assert (matrix_input and pyg_input) == False

    bec_stats = None

    
    train_sample = os.path.join(output_dir, filename + "_train.data")  # 使用output_dir路径
    val_sample = os.path.join(output_dir, filename + "_val.data")
    test_sample = os.path.join(output_dir, filename + "_test.data")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 检查是否有缓存的dataloader
    if (
        os.path.exists(train_sample)
        and os.path.exists(val_sample)
        and os.path.exists(test_sample)
        and save_dataloader
    ):
        print("Loading from saved dataloader...")
        train_loader = torch.load(train_sample)
        val_loader = torch.load(val_sample)
        test_loader = torch.load(test_sample)
        # 调整加载器参
        train_loader.pin_memory = pin_memory
        val_loader.pin_memory = pin_memory
        test_loader.pin_memory = pin_memory
        train_loader.num_workers = workers
        val_loader.num_workers = workers
        test_loader.num_workers = workers
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}")
        return (
            train_loader,
            val_loader,
            test_loader,
            train_loader.dataset.prepare_batch,
            None,
            None,
            None  
        )
    else:
        # 关键修改：读取自定义JSON文件，替换jdata(dataset)
        if not dataset_array and custom_df is None:
            import json
            # 读取你的JSON文件
            with open(dataset, 'r', encoding='utf-8') as f:
                d = json.load(f)
            # 验证数据格式
            if not isinstance(d, list) or len(d) == 0:
                raise ValueError("自定义数据必须是包含至少一个样本的列表")
            #查是否包要字
            required_fields = ['atoms', target, id_tag]
            for sample in d[:1]:  # 检查第一个样本
                for field in required_fields:
                    if field not in sample:
                        raise KeyError(f"样本缺少必要字段: {field}")
        elif custom_df is not None:
            d = custom_df.to_dict('records')
        else:
            d = dataset_array

        dat = []
        if classification_threshold is not None:
            print(
                "Using ",
                classification_threshold,
                " for classifying ",
                target,
                " data.",
            )
            print("Converting target data into 1 and 0.")
        all_targets = []

        # TODO:make an all key in qm9_dgl
        if dataset == "qm9_dgl" and target == "all":
            print("Making all qm9_dgl")
            tmp = []
            for ii in d:
                ii["all"] = [
                    ii["mu"],
                    ii["alpha"],
                    ii["homo"],
                    ii["lumo"],
                    ii["gap"],
                    ii["r2"],
                    ii["zpve"],
                    ii["U0"],
                    ii["U"],
                    ii["H"],
                    ii["G"],
                    ii["Cv"],
                ]
                tmp.append(ii)
            print("Made all qm9_dgl")
            d = tmp
        for i in d:
            target_val = i[target]
            if isinstance(target_val, list):
                if len(target_val) == 0:
                    continue  # 跳过空列
                target_val = target_val[0]  #
            if not isinstance(target_val, (int, float)):
                continue
                all_targets.append(torch.tensor(i[target], dtype=torch.float32))
                dat.append(i)

            elif (
                i[target] is not None
                and i[target] != "na"
                and not math.isnan(i[target])
            ):
                if target_multiplication_factor is not None:
                    i[target] = i[target] * target_multiplication_factor
                if classification_threshold is not None:
                    if i[target] <= classification_threshold:
                        i[target] = 0
                    elif i[target] > classification_threshold:
                        i[target] = 1
                    else:
                        raise ValueError(
                            "Check classification data type.",
                            i[target],
                            type(i[target]),
                        )

                if classification_threshold is None:
                    # 仅回归任务标准
                    all_targets.append(torch.tensor(i[target], dtype=torch.float32))
                else:
                    all_targets.append(torch.tensor([i[target]], dtype=torch.float32))
                #all_targets.append(torch.tensor([i[target]], dtype=torch.float32))
                dat.append(i)


    #required_electronic_fields = [id_tag, "Born effective charges"]  # 核心必需字段
    _ecfg2 = getattr(config.model, "electronic_config", None)
    _feats = _ecfg2.features_to_use if _ecfg2 is not None else []
    required_electronic_fields = [id_tag] + [f for f in _feats if f == "Born effective charges"]

    optional_electronic_fields = ["band_gap", "fermi", "elastic_invariants"]  # 可选字段（缺失则填充默认值）



    

    valid_dat = []
    missing_id = 0
    invalid_bec = 0
    other_missing_field = 0 # 增加一个计数器，用于其他缺失的必需字段
    total_samples = len(dat)
    for sample in dat:
        # --- 步骤 1: 校验数据 ---

        # 1.1 优先校验ID是否存在，这是最关键的字段
        if id_tag not in sample:
            missing_id += 1
            continue  # ID缺失，直接跳过此样本

        # 1.2 校验"Born effective charges"：仅当配置实际使用该特征时才强制要求
        if sample.get("Born effective charges") is None:
            if "Born effective charges" in _feats:
                invalid_bec += 1
                continue  # 需要 BEC 但缺失，跳过
            # 未使用 BEC（例如数据集只有 band_gap）：填零占位，仅内存，不写盘
            _n_atoms = len(sample.get("atoms", {}).get("elements", [])) or 1
            sample["Born effective charges"] = [
                [[0.0] * 3 for _ in range(3)] for _ in range(_n_atoms)
            ]
        else:
            try:
                bec_list = sample["Born effective charges"]
                # 使用 all() 和生成器表达式高效检查所有BEC张量的形状
                if not all(np.array(bec).shape == (3, 3) for bec in bec_list):
                    invalid_bec += 1
                    continue # BEC内部形状不 跳过
            except Exception:
                # 如果bec_list不是列表，或内部元素无法转为numpy数组，也会在这里捕获
                invalid_bec += 1
                continue # BEC格式错 （例如不 ，跳
        bec_array = np.array(sample["Born effective charges"], dtype=np.float32)
        if np.any(bec_array > 1e3) or np.any(bec_array < -1e3):
            logger.warning(
                f"样本 {sample[id_tag]} 的BEC存在极端值：\n"
                f"max={bec_array.max()}, min={bec_array.min()}\n"
                f"可能导致后续计算溢出，已自动截断"
            )
            #极值（根据实际数据分布调整阈）
            bec_array = np.clip(bec_array, -1e3, 1e3)
            truncated_count = np.sum((bec_array > 1e3) | (bec_array < -1e3))  # 统计被截断的元素数
            if truncated_count > 0:
                logger.info(
                    f"样本 {sample[id_tag]} 的BEC{truncated_count} target 存成单元素"
                    f"占总元素比例：{truncated_count / bec_array.size:.2%}"
                )
                # 若比例过高50%），提示数据异常
                if truncated_count / bec_array.size > 0.5:
                    logger.warning(f"样本 {sample[id_tag]} 超过50%的BEC元素被截断，可能原始数据分布异常")
            sample["Born effective charges"] = bec_array.tolist()  # 更新为截断后的 BEC


        # 1.3 检查其他所有必需字段是否存在
        has_missing_field = False
        for field in required_electronic_fields:
            if field not in sample:
                # logger.warning(f"样本 {sample[id_tag]} 缺失必需字段 '{field}'，跳过")
                has_missing_field = True
                break
        if has_missing_field:
            other_missing_field += 1
            continue # 存在其他缺失字 ，跳 --- 步2: 处理通过校验的有效数---
        
        electronic_feat = {}
        # 记录样本包含的电子特
        sample_features = []
        for field in required_electronic_fields + optional_electronic_fields:
            if field in sample:
                sample_features.append(field)
        logger.debug(f"样本 {sample[id_tag]} 包含的电子特征: {sample_features}")

        # 2.1 复制所有必需字段的值
        for field in required_electronic_fields:
            electronic_feat[field] = sample[field]

# 2. 配置日志器（确保全局唯一，避免重复配置）

# # 制可选字段（band_gap、fermi、elastic_invariants
        # #for field in optional_electronic_fields:  # 注意：需先定optional_electronic_fields
        #    if field in sample:  # 若数据中存在该字段，就复制；不存在则留空，后续用默认值
        # #        electronic_feat[field] = sample[field]

        # 2.2或理可要特殊理的字
        # 注意get()方法在字段已存在时也能
# 常工作，代码更简

 

        # 2.3 处理 elastic_invariants，确保是2维
        elastic_invs = sample.get("elastic_invariants", [0.0, 0.0])
        if not isinstance(elastic_invs, list):
            # logger.warning(f"样本 {sample[id_tag]} 的elastic_invariants不是列表，重置为默认值")
            elastic_invs = [0.0, 0.0]
        
        truncated_invs = elastic_invs[:2] #
        if len(truncated_invs) < 2:
            truncated_invs.extend([0.0] * (2 - len(truncated_invs))) # 不足
        
        electronic_feat["elastic_invariants"] = np.array(truncated_invs, dtype=np.float32)
        elastic_array = electronic_feat["elastic_invariants"]
        if np.any(np.abs(elastic_array) > 1e5):
            logger.warning(
                f"样本 {sample[id_tag]} 的 elastic_invariants 存在极端值：{elastic_array}\n"
                f"已截断到±1e5"
            )
            electronic_feat["elastic_invariants"] = np.clip(elastic_array, -1e5, 1e5)

        # --- 步骤 3: 存储处理结果 ---
        sample["electronic_features_raw"] = electronic_feat
        valid_dat.append(sample)

    # --- 步骤 4: 打印统计结果 ---
    filtered_count = total_samples - len(valid_dat)
    print(f"原始样本总数：{total_samples}")
    print(f"过滤的样本总数：{filtered_count}")
    print(f"  - 因缺'{id_tag}'  - 因 'Born effective charges' 缺失或格式错误被过滤：{missing_id}")
    print(f"  - 因 'Born effective charges' 缺失或格式错误被过滤：{invalid_bec}")
    print(f"  - 因其他必需字段缺失被过滤：{other_missing_field}")
    print(f"最终有效样本数：{len(valid_dat)}")




    
    dat = valid_dat
    all_target_shapes = []
    for sample in dat:
        target_val = sample[config.target]
        if isinstance(target_val, list):
            all_target_shapes.append(len(target_val))
        else:
            all_target_shapes.append(1)  # 标量视为长度1

    #查是否所有目标长度一
    unique_shapes = set(all_target_shapes)
    if len(unique_shapes) > 1:
        raise ValueError(f"目标值长度不一致: {unique_shapes}，请统一数据集格式")

    # 强制将标量转列表（确保格式统
    for sample in dat:
        target_val = sample[config.target]
        if not isinstance(target_val, list):
            sample[config.target] = [target_val]


    if len(dat) == 0:
        raise ValueError("批次内所有样本均缺失有效电子特征，无法继")
    
    if mp_id_list is not None:
        if mp_id_list == 'bulk':
            print('using mp bulk dataset')
            with open('./data/bulk_megnet_train.pkl', 'rb') as f:
                dataset_train = pk.load(f)
            with open('./data/bulk_megnet_val.pkl', 'rb') as f:
                dataset_val = pk.load(f)
            with open('./data/bulk_megnet_test.pkl', 'rb') as f:
                dataset_test = pk.load(f)
        
        if mp_id_list == 'shear':
            print('using mp shear dataset')
            with open('./data/shear_megnet_train.pkl', 'rb') as f:
                dataset_train = pk.load(f)
            with open('./data/shear_megnet_val.pkl', 'rb') as f:
                dataset_val = pk.load(f)
            with open('./data/shear_megnet_test.pkl', 'rb') as f:
                dataset_test = pk.load(f)

    else:
        id_train, id_val, id_test = get_id_train_val_test(
            total_size=len(dat),
            split_seed=split_seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            n_train=n_train,
            n_test=n_test,
            n_val=n_val,
            keep_data_order=keep_data_order,
        )
        ids_train_val_test = {}
        ids_train_val_test["id_train"] = [dat[i][id_tag] for i in id_train]
        ids_train_val_test["id_val"] = [dat[i][id_tag] for i in id_val]
        ids_train_val_test["id_test"] = [dat[i][id_tag] for i in id_test]
        dumpjson(
            data=ids_train_val_test,
            filename=os.path.join(output_dir, "ids_train_val_test.json"),
        )
        dataset_train = [dat[x] for x in id_train]
        dataset_val = [dat[x] for x in id_val]
        dataset_test = [dat[x] for x in id_test]

    if standard_scalar_and_pca:
        y_data = [i[target] for i in dataset_train]
        # pipe = Pipeline([('scale', StandardScaler())])
        if not isinstance(y_data[0], list):
            print("Running StandardScalar")
            y_data = np.array(y_data).reshape(-1, 1)
        sc = StandardScaler()

        sc.fit(y_data)
        print("Mean", sc.mean_)
        print("Variance", sc.var_)
        try:
            print("New max", max(y_data))
            print("New min", min(y_data))
        except Exception as exp:
            print(exp)
            pass
        
        pk.dump(sc, open(os.path.join(output_dir, "sc.pkl"), "wb"))

    if classification_threshold is None:
        try:
            from sklearn.metrics import mean_absolute_error

            print("MAX val:", max(all_targets))
            print("MIN val:", min(all_targets))
            print("MAD:", mean_absolute_deviation(all_targets))
            try:
                f = open(os.path.join(output_dir, "mad"), "w")
                line = "MAX val:" + str(max(all_targets)) + "\n"
                line += "MIN val:" + str(min(all_targets)) + "\n"
                line += (
                    "MAD val:"
                    + str(mean_absolute_deviation(all_targets))
                    + "\n"
                )
                f.write(line)
                f.close()
            except Exception as exp:
                print("Cannot write mad", exp)
                pass
            # Random model precited value
            x_bar = np.mean(np.array([i[target] for i in dataset_train]))
            baseline_mae = mean_absolute_error(
                np.array([i[target] for i in dataset_test]),
                np.array([x_bar for i in dataset_test]),
            )
            print("Baseline MAE:", baseline_mae)
        except Exception as exp:
            print("Data error", exp)
            pass



    if hasattr(config.model, "electronic_config"):  # 融合模型
        # 初始化电子编码器配置（与config同步）
        electronic_config = ElectronicEncoderConfig(
            max_atoms=_SAFE_ECFG(config).max_atoms,
            model_dim=_SAFE_ECFG(config).model_dim,
            n_heads=_SAFE_ECFG(config).n_heads,
            n_layers=_SAFE_ECFG(config).n_layers,
            features_to_use=_SAFE_ECFG(config).features_to_use
        )

        # 生成8维电子特征（通过ElectronicFeatureProcessor）
        train_electronic_feats = ElectronicFeatureProcessor.process(
            data_list=dataset_train,
            config=electronic_config
        )
        val_electronic_feats = ElectronicFeatureProcessor.process(
            data_list=dataset_val,
            config=electronic_config
        )
        test_electronic_feats = ElectronicFeatureProcessor.process(
            data_list=dataset_test,
            config=electronic_config
        )
        def generate_mask(data_list, max_atoms):
            masks = []
            for sample in data_list:
                # ======
                # 1. 安全获取 electronic_features_raw
                raw_feats = sample.get("electronic_features_raw", {})
                
                # 2. 检查是否有 BEC
                if "Born effective charges" in raw_feats and raw_feats["Born effective charges"] is not None:
                    bec_count = len(raw_feats["Born effective charges"])
                else:
                    # 如果没有 BEC (消融实验)，默认至少有一个全局特征，所以有效长度为 1
                    bec_count = 1
                
                # 3. 限制 bec_count 不超过 max_atoms
                valid_len = min(bec_count, max_atoms)
                
                # 4. 生成 mask
                mask = np.array([1.0]*valid_len + [0.0]*(max_atoms - valid_len), dtype=np.float32)
                # ===结束 ===
                
                masks.append(mask)
            return np.array(masks)


            
        # 生成掩码=真实原子=
        '''def generate_mask(data_list, max_atoms):'
            masks = []
            for sample in data_list:
                bec_count = len(sample["electronic_features_raw"]["Born effective charges"])
                mask = np.array([1.0]*min(bec_count, max_atoms) + [0.0]*(max_atoms - min(bec_count, max_atoms)), dtype=np.float32)
                masks.append(mask)
            return 'np.array(masks)'''
        
        train_electronic_masks = generate_mask(dataset_train, _SAFE_ECFG(config).max_atoms)
        val_electronic_masks = generate_mask(dataset_val, _SAFE_ECFG(config).max_atoms)
        test_electronic_masks = generate_mask(dataset_test, _SAFE_ECFG(config).max_atoms)
    else:
        train_electronic_feats = None
        val_electronic_feats = None
        test_electronic_feats = None
        train_electronic_masks = None
        val_electronic_masks = None
        test_electronic_masks = None


    
    # ---- 新增：Box-Cox 的 λ（只在训练集上拟合，保证与验证/测试集口径一致）----
    if str(target_transform) == "boxcox" and boxcox_lambda is None:
        try:
            from target_transform import fit_boxcox_lambda

            _y = []
            for _d in dataset_train:
                _v = _d.get(target)
                if isinstance(_v, (list, tuple, np.ndarray)) and len(_v) > 0:
                    _v = _v[0]
                try:
                    _y.append(float(_v))
                except (TypeError, ValueError):
                    continue
            boxcox_lambda = fit_boxcox_lambda(_y)
            print(
                f"[target] Box-Cox λ 在训练集({len(_y)} 条)上拟合为 {boxcox_lambda:.4f}"
                f"（λ≈0 等价于对数变换）"
            )
            try:
                import json as _json

                os.makedirs(output_dir, exist_ok=True)
                with open(os.path.join(output_dir, "boxcox_lambda.json"), "w",
                          encoding="utf-8") as _f:
                    _json.dump({"lambda": boxcox_lambda}, _f)
            except Exception:
                pass
        except Exception as _e:
            print("[target] Box-Cox λ 拟合失败，回退为 λ=0（等价对数变换）：", _e)
            boxcox_lambda = 0.0

    train_data, mean_train, std_train, bec_stats = get_pyg_dataset(
        config=config,
        dataset=dataset_train,
        id_tag=id_tag,
        atom_features=atom_features,
        target=target,
        neighbor_strategy=neighbor_strategy,
        use_canonize=use_canonize,
        name=dataset,
        line_graph=line_graph,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        classification=classification_threshold is not None,
        output_dir=output_dir,
        tmp_name="train_data",
        use_lattice=use_lattice,
        use_angle=use_angle,
        use_save=False,
        is_train=True,
        bec_stats=bec_stats,
        electronic_features=train_electronic_feats,  # 传入8维特征
        electronic_masks=train_electronic_masks,     # 传入掩码
        max_atoms=_SAFE_ECFG(config).max_atoms,
        log_target=log_target,                       # 新增：对数目标变换
        target_transform=target_transform,           # 新增：none / log1p / boxcox
        boxcox_lambda=boxcox_lambda,                 # 新增：Box-Cox 的 λ
    )
    val_data, _, _, _ = get_pyg_dataset(
        config=config,
        dataset=dataset_val,
        id_tag=id_tag,
        atom_features=atom_features,
        target=target,
        neighbor_strategy=neighbor_strategy,
        use_canonize=use_canonize,
        name=dataset,
        line_graph=line_graph,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        classification=classification_threshold is not None,
        output_dir=output_dir,
        tmp_name="val_data",
        use_lattice=use_lattice,
        use_angle=use_angle,
        use_save=False,
        is_train=False,
        mean_train=mean_train,
        std_train=std_train,
        bec_stats=bec_stats,
        electronic_features=val_electronic_feats,  # 传入8维特征
        electronic_masks=val_electronic_masks,     # 传入掩码
        max_atoms=_SAFE_ECFG(config).max_atoms,
        log_target=log_target,                     # 新增：对数目标变换
        target_transform=target_transform,         # 新增：none / log1p / boxcox
        boxcox_lambda=boxcox_lambda,               # 新增：Box-Cox 的 λ
    )
    test_data,_,_,_ = get_pyg_dataset(
        config=config,
        dataset=dataset_test,
        id_tag=id_tag,
        atom_features=atom_features,
        target=target,
        neighbor_strategy=neighbor_strategy,
        use_canonize=use_canonize,
        name=dataset,
        line_graph=line_graph,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        classification=classification_threshold is not None,
        output_dir=output_dir,
        tmp_name="test_data",
        use_lattice=use_lattice,
        use_angle=use_angle,
        use_save=False,
        is_train=False,
        mean_train=mean_train,
        std_train=std_train,
        bec_stats=bec_stats,
        electronic_features=test_electronic_feats,  # 传入8维特征
        electronic_masks=test_electronic_masks,     # 传入掩码
        max_atoms=_SAFE_ECFG(config).max_atoms,
        log_target=log_target,                      # 新增：对数目标变换
        target_transform=target_transform,          # 新增：none / log1p / boxcox
        boxcox_lambda=boxcox_lambda,                # 新增：Box-Cox 的 λ
    )

    print(f"训练集有效样本数：{len(train_data)}")
    print(f"验证集有效样本数：{len(val_data)}")
    print(f"测试集有效样本数：{len(test_data)}")


    
    collate_fn = train_data.collate
    if line_graph:
        collate_fn = train_data.collate_line_graph


    # ---- 新：高值区加权采样 ----
    # 长尾数据78% 的样ε<30，log 空间MSE样本数量"主

# # 高
# 区
# 没
    # # 这里对真实high_value_threshold 的样权（WeightedRandomSampler），"
    # 使每epoch 更繁地抽到高介电常数样采样数仍等于集大小）
    train_sampler = None
    if high_value_sampling and classification_threshold is None and len(dataset_train) > 0:
        try:
            def _target_scalar(v):
                """部分样本的 target 存成单元素列表，这里统一取标量"""
                if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0:
                    v = v[0]
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return float("nan")

            y_tr = np.array([_target_scalar(d.get(target)) for d in dataset_train],
                            dtype=np.float64)
            y_tr = np.where(np.isfinite(y_tr), y_tr, 0.0)
            w = np.where(y_tr >= float(high_value_threshold),
                         float(high_value_weight), 1.0).astype(np.float64)
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(w, dtype=torch.double),
                num_samples=len(w),
                replacement=True,
            )
            n_hi = int((y_tr >= float(high_value_threshold)).sum())
            print(
                f"[sampler] 高值区加权采样已启用：{n_hi}/{len(w)} 个样本(ε≥{high_value_threshold:g})"
                f" 权重×{high_value_weight:g}，每个 epoch 采样 {len(w)} 个"
            )
        except Exception as _e:
            print("[sampler] 加权采样构造失败，回退为普通 shuffle：", _e)
            train_sampler = None

    if model_name == "fusion_model":
        # 融合模型：使用自定义collate_fn处理电子特征批量
        _train_kwargs = (
            {"sampler": train_sampler} if train_sampler is not None else {"shuffle": True}
        )
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            num_workers=workers,
            pin_memory=pin_memory,
            collate_fn=custom_fusion_collate_fn,  # 指定自定义拼接函数
            **_train_kwargs,
        )
        val_loader = DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
            collate_fn=custom_fusion_collate_fn
        )
        test_loader = DataLoader(
            test_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
            collate_fn=custom_fusion_collate_fn
        )
    else:
        # 其他模型：使用默ollate_fn
        train_loader = DataLoader(
            dataset_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin_memory
        )
        val_loader = DataLoader(
            dataset_val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory
        )
        test_loader = DataLoader(
            dataset_test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory
        )






    #if save_dataloader:
    #    torch.save(train_loader, train_sample)
    #    torch.save(val_loader, val_sample)
    #    torch.save(test_loader, test_sample)
    
    print("n_train:", len(train_loader.dataset))
    print("n_val:", len(val_loader.dataset))
    print("n_test:", len(test_loader.dataset))
    return (
        train_loader,
        val_loader,
        test_loader,
        #train_loader.dataset.prepare_batch,
        prepare_pyg_line_graph_batch if line_graph else prepare_pyg_batch,
        mean_train,
        std_train,
        bec_stats
    )


 