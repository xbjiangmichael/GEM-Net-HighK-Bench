
import torch
import torch.nn as nn
import json
import numpy as np
from pathlib import Path
from pydantic.typing import Literal
from utils import BaseSettings
from models.electronic_encoder import ElectronicEncoderConfig, ElectronicEncoder
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# 2. 配置日志器（与data.py保持一致，避免重复）
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# 3. 配置控制台输出（可选，确保日志能打印）
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(console_handler)

class ElectronicFeatureProcessor:
    """电子结构特征处理工具（修正维度计算，增强特征表达）"""
    @staticmethod


    def calculate_bec_invariants(bec_matrix: np.ndarray) -> np.ndarray:

        # 1. 计算迹（较稳定，直接计算）
        trace = np.trace(bec_matrix)
        

        # 2. 计算行列式（对奇异矩阵添加保护）
        det = np.linalg.det(bec_matrix)
        # 限制行列式的范围（避免极端值，如1e300会导致后续计算溢出）
        det = np.clip(det, -1e10, 1e10)  # 根据业务场景调整范围
        
        # 3. 计算特征值（最危险步骤，添加多重保护）
        try:
            # 计算特征值并取实部
            eigenvalues = np.linalg.eigvals(bec_matrix).real
            
            # 过滤特征值中的NaN和inf
            eigenvalues = eigenvalues[np.isfinite(eigenvalues)]
            
            # 若过滤后无有效特征值（极端情况），用默认值替代
            if len(eigenvalues) == 0:
                eigenvalues = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # 假设3x3矩阵的默认特征值
            
            # 限制特征值范围（避免极端值导致均值/方差溢出）
            eigenvalues = np.clip(eigenvalues, -1e5, 1e5)  # 根据BEC物理意义调整范围
            
            # 计算均值和方差
            eig_mean = np.mean(eigenvalues)
            eig_var = np.var(eigenvalues)
            
        except np.linalg.LinAlgError:
            # 捕获特征值计算失败（如矩阵严重奇异），用默认值替代
            logger.warning("BEC矩阵特征值计算失败，使用默认值")
            eig_mean = 0.0
            eig_var = 0.0
        
        # 4. 确保所有不变量都是有限值（最终保险）
        invariants = np.array([trace, det, eig_mean, eig_var], dtype=np.float32)
        invariants = np.nan_to_num(invariants, nan=0.0, posinf=1e10, neginf=-1e10)  # 替换所有异常值

        assert invariants.shape == (4,), f"BEC不变量维度错误：实际{invariants.shape}，预期(4,)"

        return invariants


    @staticmethod

    def process(data_list: list, config: "ElectronicEncoderConfig") -> torch.Tensor:


        logger.info(f"config.features_to_use 的原始值: {config.features_to_use}")
        _f = config.features_to_use
        features_to_use = (["fermi", "Born effective charges", "elastic_tensor", "band_gap"]
                           if _f is None else list(_f))
        processed_batch = []
        # 获取需要使用的特征列表，默认使用全部特征
        _f = config.features_to_use
        features_to_use = (["fermi", "Born effective charges", "elastic_tensor", "band_gap"]
                           if _f is None else list(_f))
        # 校验特征合法性
        valid_features = {"fermi", "Born effective charges", "elastic_tensor", "band_gap"}
        invalid = [f for f in features_to_use if f not in valid_features]
        if invalid:
            raise ValueError(f"无效特征: {invalid}，可选特征: {valid_features}")
        # 新增：输出当前使用的电子特征
        logger.info(f"当前启用的电子特征: {features_to_use}")

        # 关键：提前计算全局特征维度和总特征维度（所有样本共用此维度）
        # 计算全局特征基础维度（根据选中的特征）
        base_global_dim = 0
        if "elastic_tensor" in features_to_use:
            base_global_dim += 2  # elastic_tensor固定贡献2维
        if "band_gap" in features_to_use:
            base_global_dim += 1  # band_gap固定贡献1维
        if "fermi" in features_to_use:
            base_global_dim += 1  # fermi固定贡献1维
        # 计算BEC维度（固定4维或0维）
        bec_dim = 4 if "Born effective charges" in features_to_use else 0
        # 总特征维度（所有样本必须保持一致）
        total_feat_dim = bec_dim + base_global_dim
        if total_feat_dim == 0:
            # 零特征模式：返回形状 [N, max_atoms, 0]，供“纯结构基线”使用
            logger.warning("features_to_use 为空：进入零特征模式（纯结构基线）")
            n = len(data_list)
            return torch.zeros((n, config.max_atoms, 0), dtype=torch.float32)

        for idx, crystal_data in enumerate(data_list):
            global_feats_list = []
            becs_3d = None
            num_atoms = 1  # 默认原子数为1（当不使用BEC时）

            # 处理Born effective charges（原子级特征）
            if "Born effective charges" in features_to_use:
                try:
                    bec_list = crystal_data["electronic_features_raw"]["Born effective charges"]
                    becs_3d = np.array(bec_list, dtype=np.float32)
                except KeyError:
                    logger.error(f"样本{idx}缺失'Born effective charges'，跳过该样本")
                    continue
                except Exception as e:
                    logger.error(f"样本{idx}解析BEC失败: {e}，跳过该样本")
                    continue

                # 处理BEC中的NaN和异常值
                if np.isnan(becs_3d).any():
                    logger.warning(f"样本{idx}的BEC含NaN，用均值填充")
                    valid_bec = becs_3d[~np.isnan(becs_3d)]
                    fill_val = valid_bec.mean() if len(valid_bec) > 0 else 0.0
                    becs_3d = np.nan_to_num(becs_3d, nan=fill_val)
                    if len(valid_bec) == 0:
                        logger.warning(f"样本{idx}的BEC全部为NaN，已用0.0填充")
                if np.any(np.isinf(becs_3d)):
                    logger.error(f"样本{idx}的BEC含无穷值，强制替换为0.0")
                    becs_3d = np.nan_to_num(becs_3d, posinf=1e3, neginf=-1e3)

                becs_3d = np.clip(becs_3d, -1e3, 1e3)
                num_atoms = becs_3d.shape[0]  # 从BEC获取原子数

            # 处理elastic_tensor（全局特征，2维不变量）
            if "elastic_tensor" in features_to_use:
                elastic_invs = crystal_data["electronic_features_raw"].get("elastic_invariants", [0.0, 0.0])
                elastic_invs = elastic_invs[:2] if len(elastic_invs) >= 2 else elastic_invs + [0.0] * (2 - len(elastic_invs))
                global_feats_list.extend(elastic_invs)

            # 处理band_gap（全局特征，1维）
            if "band_gap" in features_to_use:
                band_gap_val = crystal_data.get("band_gap", 0.0)
                try:
                    band_gap = float(band_gap_val)
                except (ValueError, TypeError):
                    logger.warning(f"样本{idx}的band_gap无效，用0.0替换")
                    band_gap = 0.0
                band_gap = np.nan_to_num(band_gap, nan=0.0)
                global_feats_list.append(band_gap)

            # 处理fermi（全局特征，1维）
            if "fermi" in features_to_use:
                fermi_val = crystal_data.get("fermi", 0.0)
                try:
                    fermi = float(fermi_val)
                except (ValueError, TypeError):
                    #logger.warning(f"样本{idx}的fermi无效，用0.0替换")
                    fermi = 0.0
                fermi = np.nan_to_num(fermi, nan=0.0)
                global_feats_list.append(fermi)

            # 构建全局特征数组并校验维度
            global_feats = np.array(global_feats_list, dtype=np.float32)
            #logger.info(f"样本{idx}全局特征维度: {len(global_feats)}, 预期: {base_global_dim}")


            if len(global_feats) != base_global_dim:
                logger.error(
                    f"样本{idx}全局特征维度错误: 实际{len(global_feats)}，"
                    f"预期{base_global_dim}（根据features_to_use计算）"
                )
                continue

            # 处理全局特征的异常值
            if not np.isfinite(global_feats).all():
                logger.warning(f"样本{idx}的全局特征含异常值，已替换")
                global_feats = np.nan_to_num(global_feats, nan=0.0, posinf=1e10, neginf=-1e10)
            global_feats = np.clip(global_feats, -1e4, 1e4)

            # 生成每原子特征
            atom_feats = []
            for atom_idx in range(num_atoms):
                # 处理BEC不变量（如果使用）
                if "Born effective charges" in features_to_use and becs_3d is not None:
                    bec_matrix = becs_3d[atom_idx]
                    bec_invariants = ElectronicFeatureProcessor.calculate_bec_invariants(bec_matrix)
                else:
                    bec_invariants = np.array([], dtype=np.float32)  # 空数组
                
                # 拼接原子特征并校验总维度
                atom_feat = np.concatenate([bec_invariants, global_feats])
                # 动态断言：校验当前样本特征维度是否与全局总维度一致
                assert atom_feat.shape == (total_feat_dim,), \
                    f"样本{idx}原子特征维度错误：实际{atom_feat.shape}，预期({total_feat_dim},)"

                atom_feats.append(atom_feat)

            # 转换为numpy数组并处理长度
            atom_feats_np = np.array(atom_feats, dtype=np.float32)
            # 填充/截断到max_atoms，使用动态计算的总维度
            if len(atom_feats_np) < config.max_atoms:
                # 填充维度为 (max_atoms - 现有数量, 总特征维度)
                padding = np.zeros((config.max_atoms - len(atom_feats_np), total_feat_dim), dtype=np.float32)
                atom_feats_np = np.vstack([atom_feats_np, padding])
            elif len(atom_feats_np) > config.max_atoms:
                atom_feats_np = atom_feats_np[:config.max_atoms, :]

            # 验证最终维度
            expected_shape = (config.max_atoms, total_feat_dim)
            if atom_feats_np.shape != expected_shape:
                logger.error(
                    f"样本{idx}最终特征维度错误: 实际{atom_feats_np.shape}, "
                    f"预期{expected_shape}，跳过该样本"
                )
                continue

            processed_batch.append(torch.from_numpy(atom_feats_np))

        if not processed_batch:
            raise ValueError("所有样本处理失败，未生成有效特征")

        # 批量拼接：[样本数, max_atoms, 总特征维度]
        return torch.stack(processed_batch, dim=0)

    



def load_electronic_data(json_path: str) -> list:
    """加载JSON电子数据（增强格式校验）"""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"电子数据文件不存在：{path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 支持单样本字典或多样本列表
        if isinstance(data, dict):
            data = [data]
        # 校验每个样本是否包含核心字段
        required_fields = ["Born effective charges"]
        for idx, sample in enumerate(data):
            for field in required_fields:
                if field not in sample:
                    logger.warning(f"样本 {idx} 缺失核心字段'{field}'，可能导致处理失败")
        return data
    except json.JSONDecodeError as e:
        logger.error(f"JSON文件解析失败：{e}")
        raise


# 测试代码（验证维度一致性）
if __name__ == "__main__":
    # 配置：input_dim=8（与处理后的特征维度匹配），max_atoms=15
    encoder_config = ElectronicEncoderConfig(
        max_atoms=15,
        input_dim=8,  # 关键修改：从2改为8
        model_dim=128,
        output_dim=128
    )
    matformer_config = MatformerConfig(
        node_features=128,
        fc_features=128
    )

    # 加载测试数据（需确保JSON文件格式正确）
    json_path = "test_electronic_data.json"
    raw_data = load_electronic_data(json_path)
    electronic_features = ElectronicFeatureProcessor.process(raw_data, encoder_config)

    # 构造PyG风格数据对象
    class DummyData:
        def __init__(self, electronic_features):
            self.electronic_features = electronic_features

    data = DummyData(electronic_features)

    # 测试编码器前向传播
    encoder = ElectronicEncoder(encoder_config)
    output = encoder(data, return_feature=True)
    logger.info(f"电子编码器输出形状：{output.shape}")  # 预期：[batch_size, 128]
    logger.info(f"与Matformer特征维度匹配：{output.shape[1] == matformer_config.fc_features}")  # 预期：True