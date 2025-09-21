import torch
from torch_geometric.data import Data
import numpy as np
from scipy.sparse import csr_matrix

def build_pyg(adata, adj_matrix, seed=42):
    """
    构建空间转录组数据的PyG图（确定性版本）
    
    参数:
        adata: AnnData对象，包含空间转录组数据
        adj_matrix: 邻接矩阵，包含边的权重信息
        seed: 随机种子，保证结果可重现
    
    返回:
        data: PyG的Data对象，表示构建的图
    """
    # 设置随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 转换节点特征为张量
    if isinstance(adata.X, csr_matrix):
        node_features = torch.FloatTensor(adata.X.toarray())
    else:
        node_features = torch.FloatTensor(adata.X)
    
    # 转换邻接矩阵
    if isinstance(adj_matrix, csr_matrix):
        adj_matrix = adj_matrix.toarray()
    
    # 确保数值稳定性 - 将非常小的值设为0
    adj_matrix = np.where(np.abs(adj_matrix) < 1e-20, 0, adj_matrix)
    
    # 按固定顺序获取非零元素坐标
    # 首先找出所有非零元素位置
    rows, cols = np.nonzero(adj_matrix)
    
    # 创建索引数组并排序，确保一致的顺序
    indices = np.arange(len(rows))
    # 对行和列进行排序，确保确定性顺序
    sorted_indices = np.lexsort((cols, rows))
    
    rows = rows[sorted_indices]
    cols = cols[sorted_indices]
    
    # 获取对应的权重
    edge_weight = adj_matrix[rows, cols]
    
    # 转换为PyTorch张量
    edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    
    # 创建PyG数据对象
    data = Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_weight,
    )
    
    return data