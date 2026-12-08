"""Module to generate networkx graphs."""
"""Implementation based on the template of ALIGNN."""
#from multiprocessing.context import ForkContext
import sys

if sys.platform != 'win32':
    from multiprocessing.context import ForkContext
from re import X
import numpy as np
import pandas as pd
from jarvis.core.specie import chem_data, get_node_attributes

# from jarvis.core.atoms import Atoms
from collections import defaultdict
from typing import List, Tuple, Sequence, Optional
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import LineGraph
from torch_geometric.data.batch import Batch
import itertools

try:
    import torch
    from tqdm import tqdm
except Exception as exp:
    print("torch/tqdm is not installed.", exp)
    pass
import logger
import logging
from models.electronic_encoder import ElectronicEncoderConfig
# pyg dataset
class PygStructureDataset(torch.utils.data.Dataset):
    """Dataset of crystal DGLGraphs."""

    def __init__(
        self,
        electronic_config: ElectronicEncoderConfig,
        df: pd.DataFrame,
        graphs: Sequence[Data],
        target: str,
        atom_features="atomic_number",
        transform=None,
        line_graph=False,
        classification=False,
        id_tag="jid",
        neighbor_strategy="",
        lineControl=True,
        mean_train=None,
        std_train=None,
        electronic_features=None,
        electronic_masks=None,  # 新增：接收掩码参数
        max_atoms: int = 31, 
        log_target: bool = False,  # 新增：标签是否做 log1p 变换（跨数量级目标推荐）
        target_transform: str = "none",  # 新增：none / log1p / boxcox（⑤ 同方差化）
        boxcox_lambda: float = 0.0,  # 新增：Box-Cox 的 λ（由训练集拟合后传入）
        
        
    ):
        """Pytorch Dataset for atomistic graphs.

        `df`: pandas dataframe from e.g. jarvis.db.figshare.data
        `graphs`: DGLGraph representations corresponding to rows in `df`
        `target`: key for label column in `df`
        """
        self.df = df
        self.graphs = graphs
        self.target = target
        self.line_graph = line_graph


        self.electronic_features = electronic_features
        self.electronic_masks = electronic_masks  # 保存掩码

        self.electronic_config = electronic_config
        self.ids = self.df[id_tag]
        self.atoms = self.df['atoms']
        self.max_atoms = max_atoms  # 关键：将参数赋值为实例属性

        # 直接使用原始标签，不再做标准化，方便在物理量纲上直接计算 MAE
        self.labels = torch.tensor(self.df[target]).type(
            torch.get_default_dtype()
        )
        if self.labels.dim() > 1:
            # 仅给出提示，不再自动展平或修改形状
            print(f"警告：标签存在多维情况，当前形状：{self.labels.shape}")

        # 打印原始标签的均值和标准差（仅用于监控）
        print("raw label mean %f std %f" % (self.labels.mean(), self.labels.std()))

        # 新增：目标变换（解决长尾/跨数量级目标的"预测值压缩"问题；⑤ 同方差化）
        #   log1p ：历史行为（λ→0 的近似 Box-Cox）
        #   boxcox：z = (y^λ − 1)/λ，λ 在训练集上按剖面似然拟合（见 target_transform.py）
        # 变换后：模型输出与标签都在变换空间，训练/早停/损失都在该空间进行；
        # 预测写 CSV / 评估时用逆变换还原到原始物理量纲（见 train.py / metrics.py）。
        from target_transform import forward_np, resolve_transform

        self.target_transform = resolve_transform(log_target, target_transform)
        # boxcox_lambda 只在 target_transform == "boxcox" 时由 data.py 赋值；
        # 走 log1p / none 时它保持 None（config 默认值），此处必须容忍 None，否则 float(None) 报错
        self.boxcox_lambda = 0.0 if boxcox_lambda is None else float(boxcox_lambda)
        self.log_target = self.target_transform != "none"
        if self.log_target:
            if classification:
                raise ValueError("目标变换与分类任务不兼容")
            if self.target_transform == "boxcox":
                if float(self.labels.min()) <= 0.0:
                    raise ValueError(
                        f"boxcox 要求标签 > 0，当前最小值 {float(self.labels.min())}"
                    )
                self.labels = torch.tensor(
                    forward_np(self.labels.numpy(), "boxcox", self.boxcox_lambda),
                    dtype=self.labels.dtype,
                )
                print(
                    "target_transform=boxcox(λ=%.4f)：标签方差 %.4f，变换后 mean %f std %f"
                    % (self.boxcox_lambda, float(self.labels.var()),
                       self.labels.mean(), self.labels.std())
                )
            else:
                if float(self.labels.min()) <= -1.0:
                    raise ValueError(
                        f"log1p 要求标签 > -1，当前最小值 {float(self.labels.min())}"
                    )
                self.labels = torch.log1p(self.labels)
                print(
                    "target_transform=log1p：标签已做 log1p 变换，log 空间 mean %f std %f"
                    % (self.labels.mean(), self.labels.std())
                )

        # 新增：物理先验基线特征（供 physics-informed 残差学习使用）
        #   p1 = -2·ln(Eg)                —— Penn 模型 ε_elec ∝ Eg^-2 的能量势垒项
        #   p2 = ln(1 + mean_atoms(tr(Z*)²)) —— 离子极化驱动力（离子极化贡献 ∝ Σ(Z*)²）
        # 这里用【原始物理量】计算，不做标准化，模型端再学一个线性组合作为 log 空间基线。
        self.physics_features = self._compute_physics_features(self.df)
        print(
            "物理基线特征(3维)：p1(-2lnEg) [%.2f, %.2f] | p2(ln(1+mean tr²)) [%.2f, %.2f] | "
            "p3(ln(1+Σtr²/V)) [%.2f, %.2f]"
            % (
                float(self.physics_features[:, 0].min()),
                float(self.physics_features[:, 0].max()),
                float(self.physics_features[:, 1].min()),
                float(self.physics_features[:, 1].max()),
                float(self.physics_features[:, 2].min()),
                float(self.physics_features[:, 2].max()),
            )
        )

        self.transform = transform

        features = self._get_attribute_lookup(atom_features)

        # load selected node representation
        # assume graphs contain atomic number in g.ndata["atom_features"]
        for g in graphs:
            z = g.x
            g.atomic_number = z
            z = z.type(torch.IntTensor).squeeze()
            f = torch.tensor(features[z]).type(torch.FloatTensor)
            if g.x.size(0) == 1:
                f = f.unsqueeze(0)
            g.x = f

        self.prepare_batch = prepare_pyg_batch
        if line_graph:
            self.prepare_batch = prepare_pyg_line_graph_batch
            print("building line graphs")
            if lineControl == False:
                self.line_graphs = []
                self.graphs = []
                for g in tqdm(graphs):
                    linegraph_trans = LineGraph(force_directed=True)
                    g_new = Data()
                    g_new.x, g_new.edge_index, g_new.edge_attr = g.x, g.edge_index, g.edge_attr
                    try:
                        lg = linegraph_trans(g)
                    except Exception as exp:
                        print(g.x, g.edge_attr, exp)
                        pass
                    lg.edge_attr = pyg_compute_bond_cosines(lg) # old cosine emb
                    # lg.edge_attr = pyg_compute_bond_angle(lg)
                    self.graphs.append(g_new)
                    self.line_graphs.append(lg)
            else:
                if neighbor_strategy == "pairwise-k-nearest":
                    self.graphs = []
                    labels = []
                    idx_t = 0
                    filter_out = 0
                    max_size = 0
                    for g in tqdm(graphs):
                        g.edge_attr = g.edge_attr.float()
                        if g.x.size(0) > max_size:
                            max_size = g.x.size(0)
                        if g.x.size(0) < 200:
                            self.graphs.append(g)
                            labels.append(self.labels[idx_t])
                        else:
                            filter_out += 1
                        idx_t += 1
                    print("filter out %d samples because of exceeding threshold of 200 for nn based method" % filter_out)
                    print("dataset max atom number %d" % max_size)
                    self.line_graphs = self.graphs
                    self.labels = labels
                    self.labels = torch.tensor(self.labels).type(
                                    torch.get_default_dtype()
                                )
                else:
                    self.graphs = []
                    for g in tqdm(graphs):
                        g.edge_attr = g.edge_attr.float()
                        self.graphs.append(g)
                    self.line_graphs = self.graphs


        if classification:
            self.labels = self.labels.view(-1).long()
            print("Classification dataset.", self.labels)

    @staticmethod
    def _compute_physics_features(df) -> torch.Tensor:
        """构造物理先验基线特征 [N, 3]（原始物理量，不标准化）。

        p1 = -2·ln(max(Eg, 0.05))：Penn 模型 ε ∝ Eg⁻² 的对数形式（电子极化势垒）；
        p2 = ln(1 + mean_atoms(tr(Z*)²))：离子极化驱动力（∝ Σ(Z*)²）的原子平均；
        p3 = ln(1 + Σ_atoms(tr(Z*)²) / V)：**离子极化密度**（Clausius–Mossotti：
             ε_ion − 1 ∝ Σ(Z*)²/V），V 为晶胞体积（Å³，取 |det(lattice_mat)|）。
        缺失字段时对应列退化为常数，不会影响训练（等价于关闭该项）。
        """
        n = len(df)
        out = np.zeros((n, 3), dtype=np.float32)
        bg = df["band_gap"].values if "band_gap" in df.columns else None
        bec = (
            df["Born effective charges"].values
            if "Born effective charges" in df.columns
            else None
        )
        atoms_col = df["atoms"].values if "atoms" in df.columns else None
        for i in range(n):
            eg = 0.0
            if bg is not None:
                try:
                    eg = float(bg[i])
                except (TypeError, ValueError):
                    eg = 0.0
                if not np.isfinite(eg):
                    eg = 0.0
            out[i, 0] = -2.0 * np.log(max(eg, 0.05))

            t2_mean, t2_sum = 0.0, 0.0
            if bec is not None:
                try:
                    b = np.asarray(bec[i], dtype=np.float64)
                    if b.ndim == 3 and b.shape[0] > 0:
                        tr = np.trace(b, axis1=1, axis2=2)
                        tr = tr[np.isfinite(tr)]
                        if tr.size:
                            t2_mean = float(np.mean(tr**2))
                            t2_sum = float(np.sum(tr**2))
                except Exception:
                    t2_mean, t2_sum = 0.0, 0.0
            out[i, 1] = np.log1p(max(t2_mean, 0.0))

            vol = 0.0
            if atoms_col is not None:
                try:
                    a = atoms_col[i]
                    lat = a.get("lattice_mat") if isinstance(a, dict) else None
                    if lat is not None:
                        vol = abs(float(np.linalg.det(np.asarray(lat, dtype=np.float64))))
                except Exception:
                    vol = 0.0
            out[i, 2] = np.log1p(t2_sum / max(vol, 1e-6))
        return torch.tensor(out)

    @staticmethod
    def _get_attribute_lookup(atom_features: str = "cgcnn"):
        """Build a lookup array indexed by atomic number."""
        max_z = max(v["Z"] for v in chem_data.values())

        # get feature shape (referencing Carbon)
        template = get_node_attributes("C", atom_features)

        features = np.zeros((1 + max_z, len(template)))

        for element, v in chem_data.items():
            z = v["Z"]
            x = get_node_attributes(element, atom_features)

            if x is not None:
                features[z, :] = x

        return features

    def __len__(self):
        """Get length."""
        return self.labels.shape[0]

    def __getitem__(self, idx):
        """Get StructureDataset sample. 新增电子特征和掩码的返回"""
        g = self.graphs[idx]  # 获取图对象
        label = self.labels[idx]  # 获取标签
        #print(f"样本 {self.ids[idx]} 处理后标签：{label}")  # 检查是否有NaN/Inf


        sample_id = self.ids[idx]

        # 校验图结构有效性
        if g.x.size(0) == 0:
            logger.error(f"样本 {self.ids[idx]} 图结构异常：原子数为0")
            return None  # 标记为无效样本
        if g.edge_index.size(1) == 0 and self.line_graph:
            logger.error(f"样本 {self.ids[idx]} 图结构异常：无边信息（无法构建线图）")
            return None



        # 将标签存储到图对象中（关键修改）
        g.y = label.unsqueeze(0)  # 存储标签，形状为 [1]

        # 新增：物理先验基线特征（Penn 模型 + BEC 离子极化），供融合模型做对数残差学习
        if self.physics_features is not None:
            g.physics_features = self.physics_features[idx].float()

        # 添加电子特征和掩码（如果存在）
        if self.electronic_features is not None:
            raw_feat = self.electronic_features[idx]
            # 校验形状：必须为[max_atoms, 8]
            expected_dim = self.electronic_config.input_dim  # 新增：需在初始化时传入electronic_config
            if raw_feat.shape != (self.max_atoms, expected_dim):
                raise ValueError(
                    f"样本 {idx} 电子特征形状错误：{raw_feat.shape}\n"
                    f"需为({self.max_atoms}, {expected_dim})，实际选择的特征: {self.electronic_config.features_to_use}"
                )

            #print(f"max_atoms配置：{self.max_atoms}，样本{idx}电子特征形状：{raw_feat.shape}")

            # 转换为张量并赋值
            #g.electronic_features = torch.tensor(raw_feat, dtype=torch.float32)
            if isinstance(raw_feat, np.ndarray):
                g.electronic_features = torch.from_numpy(raw_feat).float()  # numpy转tensor
            else:
                g.electronic_features = raw_feat.clone().detach().float()  # tensor复制（保留梯度无关）
        if self.electronic_masks is not None:
            g.electronic_mask = torch.tensor(
                self.electronic_masks[idx], dtype=torch.float32
            )
        if self.transform:
            g = self.transform(g)
            #if self.line_graph:
            #    lg = self.transform(lg)  # 线图也应用transform（如果需要）

        # 获取晶格信息（从atoms中提取）
        atoms = self.atoms.iloc[idx]  # 从df的'atoms'列获取当前样本的原子结构
        lattice = torch.tensor(atoms['lattice_mat'], dtype=torch.float32)

        if self.line_graph:
            lg = self.line_graphs[idx]
            lg.y = label.unsqueeze(0)
            return g, lg, lattice, label, sample_id  # 新增sample_id在最后
        else:
            return g, None, lattice, label, sample_id  # 新增sample_id在最后





    def setup_standardizer(self, ids):
        """Atom-wise feature standardization transform."""
        x = torch.cat(
            [
                g.x
                for idx, g in enumerate(self.graphs)
                if idx in ids
            ]
        )
        self.atom_feature_mean = x.mean(0)
        self.atom_feature_std = x.std(0)

        self.transform = PygStandardize(
            self.atom_feature_mean, self.atom_feature_std
        )

    @staticmethod
    def collate(samples: List[Tuple[Data, torch.Tensor]]):
        """Dataloader helper to batch graphs cross `samples`."""
        graphs, labels = map(list, zip(*samples))
        batched_graph = Batch.from_data_list(graphs)
        return batched_graph, torch.tensor(labels)

    @staticmethod
    def collate_line_graph(
        samples: List[Tuple[Data, Data, torch.Tensor, torch.Tensor]]
    ):
        """Dataloader helper to batch graphs cross `samples`."""
        graphs, line_graphs, lattice, labels = map(list, zip(*samples))
        batched_graph = Batch.from_data_list(graphs)
        batched_line_graph = Batch.from_data_list(line_graphs)

        # 修正：手动拼接电子特征，确保3维形状
        if hasattr(graphs[0], 'electronic_features'):
            # 1. 获取第一个样本的特征和形状
            first_sample_feat = graphs[0].electronic_features  # 特征张量
            first_sample_shape = first_sample_feat.shape       # torch.Size对象（如 [62]）
            
            # 2. 修正：用len()判断维度（torch.Size的长度=维度数）
            print(f"拼接前单样本特征形状：{first_sample_shape}，维度数：{len(first_sample_shape)}")
            assert len(first_sample_shape) == 2, \
                f"拼接前单样本不是2维！实际维度数：{len(first_sample_shape)}，形状：{first_sample_shape}"
            
            # 3. 拼接批次（仅当单样本是2维时才执行）
            batched_electronic = torch.stack(
                [g.electronic_features for g in graphs], dim=0
            )
            print(f"拼接后批次特征形状：{batched_electronic.shape}")
            assert len(batched_electronic.shape) == 3, \
                f"批次特征不是3维！实际维度数：{len(batched_electronic.shape)}"
            
            batched_graph.electronic_features = batched_electronic

        # 原有逻辑处理晶格和标签
        if len(labels[0].size()) > 0:
            return batched_graph, batched_line_graph, torch.cat([i.unsqueeze(0) for i in lattice]), torch.stack(labels)
        else:
            return batched_graph, batched_line_graph, torch.cat([i.unsqueeze(0) for i in lattice]), torch.tensor(labels)

def canonize_edge(
    src_id,
    dst_id,
    src_image,
    dst_image,
):
    """Compute canonical edge representation.

    Sort vertex ids
    shift periodic images so the first vertex is in (0,0,0) image
    """
    # store directed edges src_id <= dst_id
    if dst_id < src_id:
        src_id, dst_id = dst_id, src_id
        src_image, dst_image = dst_image, src_image

    # shift periodic images so that src is in (0,0,0) image
    if not np.array_equal(src_image, (0, 0, 0)):
        shift = src_image
        src_image = tuple(np.subtract(src_image, shift))
        dst_image = tuple(np.subtract(dst_image, shift))

    assert src_image == (0, 0, 0)

    return src_id, dst_id, src_image, dst_image


def nearest_neighbor_edges_submit(
    atoms=None,
    cutoff=8,
    max_neighbors=12,
    id=None,
    use_canonize=False,
    use_lattice=False,
    use_angle=False,
):
    """Construct k-NN edge list."""
    # returns List[List[Tuple[site, distance, index, image]]]
    lat = atoms.lattice
    all_neighbors = atoms.get_all_neighbors(r=cutoff)
    min_nbrs = min(len(neighborlist) for neighborlist in all_neighbors)

    attempt = 0
    if min_nbrs < max_neighbors:
        lat = atoms.lattice
        if cutoff < max(lat.a, lat.b, lat.c):
            r_cut = max(lat.a, lat.b, lat.c)
        else:
            r_cut = 2 * cutoff
        attempt += 1
        return nearest_neighbor_edges_submit(
            atoms=atoms,
            use_canonize=use_canonize,
            cutoff=r_cut,
            max_neighbors=max_neighbors,
            id=id,
        )
    
    edges = defaultdict(set)
    for site_idx, neighborlist in enumerate(all_neighbors):

        # sort on distance
        neighborlist = sorted(neighborlist, key=lambda x: x[2])
        distances = np.array([nbr[2] for nbr in neighborlist])
        ids = np.array([nbr[1] for nbr in neighborlist])
        images = np.array([nbr[3] for nbr in neighborlist])

        # find the distance to the k-th nearest neighbor
        max_dist = distances[max_neighbors - 1]
        ids = ids[distances <= max_dist]
        images = images[distances <= max_dist]
        distances = distances[distances <= max_dist]
        for dst, image in zip(ids, images):
            src_id, dst_id, src_image, dst_image = canonize_edge(
                site_idx, dst, (0, 0, 0), tuple(image)
            )
            if use_canonize:
                edges[(src_id, dst_id)].add(dst_image)
            else:
                edges[(site_idx, dst)].add(tuple(image))

        if use_lattice:
            edges[(site_idx, site_idx)].add(tuple(np.array([0, 0, 1])))
            edges[(site_idx, site_idx)].add(tuple(np.array([0, 1, 0])))
            edges[(site_idx, site_idx)].add(tuple(np.array([1, 0, 0])))
            edges[(site_idx, site_idx)].add(tuple(np.array([0, 1, 1])))
            edges[(site_idx, site_idx)].add(tuple(np.array([1, 0, 1])))
            edges[(site_idx, site_idx)].add(tuple(np.array([1, 1, 0])))
            
    return edges



def pair_nearest_neighbor_edges(
        atoms=None,
        pair_wise_distances=6,
        use_lattice=False,
        use_angle=False,
):
    """Construct pairwise k-fully connected edge list."""
    smallest = pair_wise_distances
    lattice_list = torch.as_tensor(
        [[0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]).float()

    lattice = torch.as_tensor(atoms.lattice_mat).float()
    pos = torch.as_tensor(atoms.cart_coords)
    atom_num = pos.size(0)
    lat = atoms.lattice
    radius_needed = min(lat.a, lat.b, lat.c) * (smallest / 2 - 1e-9)
    r_a = (np.floor(radius_needed / lat.a) + 1).astype(np.int)
    r_b = (np.floor(radius_needed / lat.b) + 1).astype(np.int)
    r_c = (np.floor(radius_needed / lat.c) + 1).astype(np.int)
    period_list = np.array([l for l in itertools.product(*[list(range(-r_a, r_a + 1)), list(range(-r_b, r_b + 1)), list(range(-r_c, r_c + 1))])])
    period_list = torch.as_tensor(period_list).float()
    n_cells = period_list.size(0)
    offset = torch.matmul(period_list, lattice).view(n_cells, 1, 3)
    expand_pos = (pos.unsqueeze(0).expand(n_cells, -1, -1) + offset).transpose(0, 1).contiguous()
    dist = (pos.unsqueeze(1).unsqueeze(1) - expand_pos.unsqueeze(0))  # [n, 1, 1, 3] - [1, n, n_cell, 3] -> [n, n, n_cell, 3]
    dist2, index = torch.sort(dist.norm(dim=-1), dim=-1, stable=True)
    max_value = dist2[:, :, smallest - 1]  # [n, n]
    mask = (dist.norm(dim=-1) <= max_value.unsqueeze(-1))  # [n, n, n_cell]
    shift = torch.matmul(lattice_list, lattice).repeat(atom_num, 1)
    shift_src = torch.arange(atom_num).unsqueeze(-1).repeat(1, lattice_list.size(0))
    shift_src = torch.cat([shift_src[i,:] for i in range(shift_src.size(0))])
    
    indices = torch.where(mask)
    dist_target = dist[indices]
    u, v, _ = indices
    if use_lattice:
        u = torch.cat((u, shift_src), dim=0)
        v = torch.cat((v, shift_src), dim=0)
        dist_target = torch.cat((dist_target, shift), dim=0)
        assert u.size(0) == dist_target.size(0)

    return u, v, dist_target

def build_undirected_edgedata(
    atoms=None,
    edges={},
):
    """Build undirected graph data from edge set.

    edges: dictionary mapping (src_id, dst_id) to set of dst_image
    r: cartesian displacement vector from src -> dst
    """
    # second pass: construct *undirected* graph
    # import pprint
    u, v, r = [], [], []
    for (src_id, dst_id), images in edges.items():

        for dst_image in images:
            # fractional coordinate for periodic image of dst
            dst_coord = atoms.frac_coords[dst_id] + dst_image
            # cartesian displacement vector pointing from src -> dst
            d = atoms.lattice.cart_coords(
                dst_coord - atoms.frac_coords[src_id]
            )
            # if np.linalg.norm(d)!=0:
            # print ('jv',dst_image,d)
            # add edges for both directions
            for uu, vv, dd in [(src_id, dst_id, d), (dst_id, src_id, -d)]:
                u.append(uu)
                v.append(vv)
                r.append(dd)

    u = torch.tensor(u)
    v = torch.tensor(v)
    r = torch.tensor(r).type(torch.get_default_dtype())

    return u, v, r


class PygGraph(object):
    """Generate a graph object."""

    def __init__(
        self,
        nodes=[],
        node_attributes=[],
        edges=[],
        edge_attributes=[],
        color_map=None,
        labels=None,
    ):
        """
        Initialize the graph object.

        Args:
            nodes: IDs of the graph nodes as integer array.

            node_attributes: node features as multi-dimensional array.

            edges: connectivity as a (u,v) pair where u is
                   the source index and v the destination ID.

            edge_attributes: attributes for each connectivity.
                             as simple as euclidean distances.
        """
        self.nodes = nodes
        self.node_attributes = node_attributes
        self.edges = edges
        self.edge_attributes = edge_attributes
        self.color_map = color_map
        self.labels = labels

    @staticmethod
    def atom_dgl_multigraph(
        atoms=None,
        neighbor_strategy="k-nearest",
        cutoff=8.0, 
        max_neighbors=12,
        atom_features="cgcnn",
        max_attempts=3,
        id: Optional[str] = None,
        compute_line_graph: bool = True,
        use_canonize: bool = False,
        use_lattice: bool = False,
        use_angle: bool = False,
    ):
        if neighbor_strategy == "k-nearest":
            edges = nearest_neighbor_edges_submit(
                atoms=atoms,
                cutoff=cutoff,
                max_neighbors=max_neighbors,
                id=id,
                use_canonize=use_canonize,
                use_lattice=use_lattice,
                use_angle=use_angle,
            )
            u, v, r = build_undirected_edgedata(atoms, edges)
        elif neighbor_strategy == "pairwise-k-nearest":
            u, v, r = pair_nearest_neighbor_edges(
                atoms=atoms,
                pair_wise_distances=2,
                use_lattice=use_lattice,
                use_angle=use_angle,
            )
        else:
            raise ValueError("Not implemented yet", neighbor_strategy)
        

        # build up atom attribute tensor
        sps_features = []
        for ii, s in enumerate(atoms.elements):
            feat = list(get_node_attributes(s, atom_features=atom_features))
            sps_features.append(feat)
        sps_features = np.array(sps_features)
        node_features = torch.tensor(sps_features).type(
            torch.get_default_dtype()
        )
        edge_index = torch.cat((u.unsqueeze(0), v.unsqueeze(0)), dim=0).long()
        g = Data(x=node_features, edge_index=edge_index, edge_attr=r)

        if compute_line_graph:
            linegraph_trans = LineGraph(force_directed=True)
            g_new = Data()
            g_new.x, g_new.edge_index, g_new.edge_attr = g.x, g.edge_index, g.edge_attr
            lg = linegraph_trans(g)
            lg.edge_attr = pyg_compute_bond_cosines(lg)
            return g_new, lg
        else:
            return g

def pyg_compute_bond_cosines(lg):
    """Compute bond angle cosines from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    src, dst = lg.edge_index
    x = lg.x
    r1 = -x[src]
    r2 = x[dst]
    bond_cosine = torch.sum(r1 * r2, dim=1) / (
        torch.norm(r1, dim=1) * torch.norm(r2, dim=1)
    )
    bond_cosine = torch.clamp(bond_cosine, -1, 1)
    return bond_cosine

def pyg_compute_bond_angle(lg):
    """Compute bond angle from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    src, dst = lg.edge_index
    x = lg.x
    r1 = -x[src]
    r2 = x[dst]
    a = (r1 * r2).sum(dim=-1) # cos_angle * |pos_ji| * |pos_jk|
    b = torch.cross(r1, r2).norm(dim=-1) # sin_angle * |pos_ji| * |pos_jk|
    angle = torch.atan2(b, a)
    return angle



class PygStandardize(torch.nn.Module):
    """Standardize atom_features: subtract mean and divide by std."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        """Register featurewise mean and standard deviation."""
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, g: Data):
        """Apply standardization to atom_features."""
        h = g.x
        g.x = (h - self.mean) / self.std
        return g



def prepare_pyg_batch(
    batch: Tuple[Data, torch.Tensor], device=None, non_blocking=False
):
    """Send batched dgl crystal graph to device."""
    g, t = batch
    batch = (
        g.to(device),
        t.to(device, non_blocking=non_blocking),
    )

    return batch


def prepare_pyg_line_graph_batch(
    batch: Tuple[Tuple[Data, Data, torch.Tensor], torch.Tensor],
    device=None,
    non_blocking=False,
):
    """Send line graph batch to device.

    Note: the batch is a nested tuple, with the graph and line graph together
    """
    g, lg, lattice, t = batch
    batch = (
        (
            g.to(device),
            lg.to(device),
            lattice.to(device, non_blocking=non_blocking),
        ),
        t.to(device, non_blocking=non_blocking),
    )

    return batch

