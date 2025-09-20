import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix, issparse
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_distances, pairwise_distances

def spatial_donising(
        adata: sc.AnnData,
        alpha: float,
        beta: float,
        n_neighbors: int,
        n_pcs: int,
        new_n_pcs: int,
        morphology_key: str
) -> (sc.AnnData, np.ndarray):
    """
    进行空间转录组学数据的重构分析，并对重构后的数据执行新的PCA。
    
    参数:
    adata: sc.AnnData对象，包含转录组学和空间位置信息的数据
    alpha: 重构时的平衡系数，用于平衡重构数据和原始数据
    beta: 组织学形态特征的权重系数，0为仅使用基因表达，1为仅使用形态学特征
    n_neighbors: 空间邻居的数量
    n_pcs: PCA降维时选择的主成分数量
    new_n_pcs: 重构后进行新PCA时的主成分数量
    morphology_key: 存储形态学特征PCA结果的键名

    返回:
    adata: sc.AnnData对象，重构后的数据，包含新的PCA结果
    conns: 加权连接矩阵
    """

    # 最原始的表达矩阵
    adata.layers['counts'] = adata.X

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    # 原始表达矩阵的log1p
    adata.layers['log1p'] = adata.X

    # 使用高变基因做第一次PCA
    sc.pp.pca(adata, n_comps=n_pcs, mask_var="highly_variable")
    
    adata.obsm['X_pca_1'] = adata.obsm['X_pca'].copy()
    adata.uns['pca_1'] = adata.uns['pca'].copy()

    coord = adata.obsm['spatial']
    neigh = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean').fit(coord)
    nbrs = neigh.kneighbors_graph(coord) # 空间邻居的邻接矩阵

    # 依据PCA1，计算表达相似度
    dists = np.exp(2 - cosine_distances(adata.obsm['X_pca'])) - 1

    # 计算形态学特征相似度
    morph_similarity = 1 - pairwise_distances(adata.obsm[morphology_key], metric="cosine")
    morph_similarity[morph_similarity < 0] = 0  # 将负值置为0

    conns = nbrs.T.toarray() * dists

    if beta > 0:
        conns = conns  + (nbrs.T.toarray() * morph_similarity * beta)

    X = adata.X.toarray() if issparse(adata.X) else adata.X

    # X_rec 是重构后的数据矩阵，使用alpha平衡空间邻居信息和表达量
    X_rec = alpha * np.matmul(conns / np.sum(conns, axis=0, keepdims=True), X) + X

    # 对连接矩阵进行归一化处理
    conns = conns / np.sum(conns, axis=0, keepdims=True)

    # 将重构后的矩阵保存为稀疏矩阵并赋值给adata.X
    adata.X = csr_matrix(X_rec)

    # 临时将X转换为密集矩阵进行PCA
    temp_X = adata.X.toarray() if issparse(adata.X) else adata.X
    adata.X = temp_X
    
    sc.pp.pca(adata, n_comps=new_n_pcs, mask_var="highly_variable")
    
    adata.obsm['X_pca_2'] = adata.obsm['X_pca'].copy()
    adata.uns['pca_2'] = adata.uns['pca'].copy()
    
    # 将X转回稀疏矩阵
    adata.X = csr_matrix(adata.X)

    # 将重构过程中的参数保存到adata.uns中，便于后续追溯
    adata.uns['spatial_donising'] = {
        'params': {
            'alpha': alpha,
            'beta': beta,
            'n_neighbors': n_neighbors,
            'n_pcs': n_pcs,
            'new_n_pcs': new_n_pcs,
            'morphology_key': morphology_key
        }
    }

    return adata, conns