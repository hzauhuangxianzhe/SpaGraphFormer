import numpy as np
import scanpy as sc
import torch
from torch_geometric.data import Data

def prepare_pyg_data(adata: sc.AnnData, conns: np.ndarray, obsm_key: str = 'X_pca_2') -> Data:
    """
    从重构后的AnnData对象和连接矩阵中准备PyTorch Geometric的数据格式。
    
    参数:
    adata: sc.AnnData
        重构后的AnnData对象，包含降维结果。
    conns: np.ndarray
        加权连接矩阵。
    obsm_key: str, default='X_pca_2'
        用于提取节点特征的obsm键名，例如'X_pca', 'X_umap'等。
    
    返回:
    data: torch_geometric.data.Data
        PyG格式的数据对象。
    """
    # 从指定的obsm键中提取特征
    node_features = torch.tensor(adata.obsm[obsm_key], dtype=torch.float)
    
    # 构建边索引和边属性
    edge_index = torch.nonzero(torch.tensor(conns), as_tuple=False).T
    edge_attr = torch.tensor(conns[conns.nonzero()], dtype=torch.float)
    
    # 创建PyG数据对象
    adata_pyg = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
    
    return adata_pyg