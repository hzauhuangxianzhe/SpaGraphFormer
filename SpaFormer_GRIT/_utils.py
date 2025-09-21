from typing import Optional, Tuple
import os
import uuid
import numpy as np
from collections import deque
import random
import anndata as ad
import scanpy as sc
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
import torch
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from natsort import natsorted
import numpy as np
import libpysal
import esda
from esda.moran import Moran
from esda.geary import Geary
from scipy.sparse import issparse
import pandas as pd
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_optimal_resolution(
    adata: ad.AnnData,
    target_clusters: int,
    clustering_method: str = 'louvain',
    random_state: int = 42,
    max_step_reductions: int = 10,
    stability_repeats: int = 10,
    min_step_size: float = 1e-6,
    initial_step_size: float = 0.05
) -> float:
    """
    寻找能产生目标簇数的最优分辨率参数。
    从分辨率1.0开始，自动确定搜索范围和方向。
    
    参数:
        adata: AnnData对象，包含单细胞数据
        target_clusters: 目标簇数
        clustering_method: 聚类方法，'louvain'或'leiden'
        random_state: 随机种子
        max_step_reductions: 最大步长减少次数
        stability_repeats: 稳定性验证重复次数
        min_step_size: 最小步长
        initial_step_size: 初始搜索步长
        
    返回:
        找到的最优分辨率值
        
    异常:
        ValueError: 当无法找到目标簇数时抛出
    """
    import uuid
    from collections import deque
    from typing import Optional, Tuple
    
    temp_key = f'temp_clustering_{uuid.uuid4().hex}'
    adata_obs = adata.obs
    cluster_cache = {}

    def run_clustering(resolution: float, use_cache: bool = True) -> Optional[int]:
        if use_cache and resolution in cluster_cache:
            return cluster_cache[resolution]
        try:
            if clustering_method == 'louvain':
                sc.tl.louvain(adata, neighbors_key='neighbors', resolution=resolution, random_state=random_state, key_added=temp_key)
            else:
                sc.tl.leiden(adata, neighbors_key='neighbors', resolution=resolution, random_state=random_state, key_added=temp_key,
                            flavor="igraph")
            clusters = adata_obs[temp_key].nunique()
            
            if use_cache:
                cluster_cache[resolution] = clusters
                
            return clusters
        except Exception as e:
            print(f"在分辨率 {resolution} 运行聚类时出错: {str(e)}")
            return None

    def verify_stability(resolution: float, repeats: int = stability_repeats) -> bool:
        target_result = run_clustering(resolution)
        
        for i in range(repeats - 1):
            clusters = run_clustering(resolution, use_cache=False)
            if clusters != target_result:
                return False
        
        return True

    def has_crossed_target(prev_clusters: int, current_clusters: int) -> bool:
        return ((prev_clusters > target_clusters and current_clusters < target_clusters) or
                (prev_clusters < target_clusters and current_clusters > target_clusters))

    closest_resolution = None
    smallest_diff = float('inf')

    try:
        initial_resolution = 1.0
        initial_clusters = run_clustering(initial_resolution)
        
        if initial_clusters is None:
            raise ValueError(f"无法在初始分辨率 {initial_resolution} 运行聚类")
        
        if initial_clusters == target_clusters:
            if verify_stability(initial_resolution):
                return initial_resolution
        
        if initial_clusters < target_clusters:
            min_resolution = initial_resolution
            min_clusters = initial_clusters
            
            max_resolution = 2.0
            max_clusters = run_clustering(max_resolution)
            
            if max_clusters is None:
                raise ValueError(f"无法在分辨率 {max_resolution} 运行聚类")
                
            if max_clusters < target_clusters:
                raise ValueError(
                    f"即使在分辨率 {max_resolution} 下也只能产生 {max_clusters} 个簇，"
                    f"无法达到目标簇数 {target_clusters}"
                )
        else:
            max_resolution = initial_resolution
            max_clusters = initial_clusters
            
            min_resolution = 1e-5
            min_clusters = run_clustering(min_resolution)
            
            if min_clusters is None:
                raise ValueError(f"无法在分辨率 {min_resolution} 运行聚类")
                
            if min_clusters > target_clusters:
                raise ValueError(
                    f"即使在分辨率 {min_resolution} 下也仍产生 {min_clusters} 个簇，"
                    f"无法达到目标簇数 {target_clusters}"
                )
        
        if not (min_clusters <= target_clusters <= max_clusters):
            raise ValueError(
                f"目标簇数 {target_clusters} 超出了分辨率范围 [{min_resolution}, {max_resolution}] "
                f"能产生的簇数范围 [{min_clusters}, {max_clusters}]"
            )

        search_queue = deque()
        search_queue.append((max_resolution, min_resolution, initial_step_size))
        step_reduction_count = 0
        optimal_resolution = None

        while search_queue and step_reduction_count < max_step_reductions:
            start_res, end_res, step_size = search_queue.popleft()

            if step_size < min_step_size:
                break

            current_resolution = start_res
            prev_clusters = None
            prev_resolution = None

            while current_resolution >= end_res:
                clusters = run_clustering(current_resolution)
                if clusters is None:
                    current_resolution -= step_size
                    continue

                diff = abs(clusters - target_clusters)
                if diff < smallest_diff:
                    smallest_diff = diff
                    closest_resolution = current_resolution

                if clusters == target_clusters:
                    if verify_stability(current_resolution):
                        optimal_resolution = current_resolution
                        search_queue.clear()
                        break
                else:
                    if prev_clusters is not None:
                        if has_crossed_target(prev_clusters, clusters):
                            new_step_size = step_size / 10
                            search_queue.appendleft((prev_resolution, current_resolution, new_step_size))
                            step_reduction_count += 1
                            break

                    if step_size > 0.01 and abs(clusters - target_clusters) <= 5:
                        new_step_size = 0.01
                        search_queue.appendleft((current_resolution, end_res, new_step_size))
                        break

                prev_clusters = clusters
                prev_resolution = current_resolution
                current_resolution -= step_size

                if clusters <= 1 or clusters >= adata.n_obs:
                    break

            if optimal_resolution is not None:
                break

        if optimal_resolution is None:
            raise ValueError(
                f"在分辨率范围 [{min_resolution}, {max_resolution}] 内无法找到能产生 {target_clusters} 个簇的稳定分辨率。"
                f"最接近的分辨率是 {closest_resolution}，产生 {cluster_cache.get(closest_resolution)} 个簇。"
            )

        return optimal_resolution

    finally:
        adata.obs.drop(columns=[temp_key], inplace=True, errors='ignore')



def purity_score(y_true, y_pred):
    """
    计算聚类结果的纯度 (purity) 指标

    参数：
        y_true : 样本的真实标签。
        y_pred : 聚类算法得到的预测标签。

    返回：
        float: 纯度指标的计算结果，其值介于 0 到 1 之间。
    """
    contingency_matrix = confusion_matrix(y_true, y_pred)
    return np.sum(np.max(contingency_matrix, axis=0)) / np.sum(contingency_matrix)

def refine_spatial_domains(y_pred, coord, n_neighbors=6):
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(coord)
    distances, indices = nbrs.kneighbors(coord)
    indices = indices[:,1:]
    
    y_refined = pd.Series(index=y_pred.index, dtype='object')
    
    for i in range(y_pred.shape[0]):
        idx = y_pred.index[i]
        neighbor_indices = [y_pred.index[idx_j] for idx_j in indices[i,:]]
        
        neighbor_labels = y_pred.loc[neighbor_indices]
        y_pred_count = neighbor_labels.value_counts()
        
        current_label = y_pred.loc[idx]
        
        if current_label in y_pred_count and (y_pred_count.loc[current_label] < n_neighbors/2) and (y_pred_count.max() >= n_neighbors/2):
            y_refined.loc[idx] = y_pred_count.idxmax()
        else:
            y_refined.loc[idx] = current_label
    
    y_refined = pd.Categorical(
        values=y_refined.astype('U'),
        categories=natsorted(map(str, y_refined.unique())),
    )
    
    return y_refined




def calculate_spatial_autocorrelation(adata, genes=None, gene_list_file=None, layer=None, k=15, 
                                     permutations=10000, transformation='r', stat_type='both',
                                     output_file=None, output_dir=None):
    """
    计算AnnData对象中特定基因的空间自相关统计量（莫兰指数和/或基瑞统计量）。
    
    参数:
    -----------
    adata : AnnData
        包含空间数据和基因表达的AnnData对象
    genes : str或list, 可选
        要计算统计量的基因名称
    gene_list_file : str, 可选
        包含基因列表的文件路径，每行一个基因名
    layer : str, 可选
        用于表达值的层（None表示使用adata.X，或'log1p'等）
    k : int, 默认=15
        KNN权重的邻居数量
    permutations : int, 默认=10000
        显著性测试的排列次数
    transformation : str, 默认='r'
        权重转换类型，默认为行标准化('r')。其他选项包括:
        'B': 二元权重
        'D': 双标准化权重
        'U': 未转换(一般权重)
        'V': 方差稳定权重
    stat_type : str, 默认='both'
        要计算的统计量类型: 'moran', 'geary', 或 'both'
    output_file : str, 可选
        结果保存的CSV文件名
    output_dir : str, 可选
        结果保存的目录路径，如果不存在将被创建
        
    返回:
    --------
    pd.DataFrame
        包含每个基因空间自相关统计信息的DataFrame
    """
    # Validate input parameter combinations
    if genes is None and gene_list_file is None:
        raise ValueError("Either 'genes' or 'gene_list_file' must be provided")
    
    # Load genes from file if specified
    if gene_list_file is not None:
        try:
            with open(gene_list_file, 'r') as f:
                file_genes = [line.strip() for line in f if line.strip()]
            
            if genes is not None:
                # Combine with any directly specified genes
                if isinstance(genes, str):
                    genes = [genes]
                genes = list(set(genes + file_genes))
            else:
                genes = file_genes
                
            print(f"Loaded {len(file_genes)} genes from {gene_list_file}")
        except Exception as e:
            raise IOError(f"Error reading gene list file: {e}")
    
    # Ensure genes is a list
    if isinstance(genes, str):
        genes = [genes]
    
    # Validate stat_type parameter
    valid_stat_types = ['moran', 'geary', 'both']
    if stat_type not in valid_stat_types:
        raise ValueError(f"stat_type must be one of {valid_stat_types}")
    
    # Extract spatial coordinates
    if 'spatial' not in adata.obsm:
        raise ValueError("Spatial coordinates not found in adata.obsm['spatial']")
    
    spatial_coords = adata.obsm['spatial']
    
    # Create KNN weights
    knn = libpysal.weights.KNN.from_array(spatial_coords, k=k)
    w = knn
    
    # Initialize results container
    results = []
    skipped_genes = []
    
    for gene in genes:
        if gene not in adata.var_names:
            skipped_genes.append(gene)
            continue
        
        # Extract gene expression
        if layer is None:
            # Use adata.X
            gene_idx = adata.var_names.get_loc(gene)
            expr = adata.X[:, gene_idx]
        else:
            # Use specified layer
            if layer not in adata.layers:
                raise ValueError(f"Layer '{layer}' not found in adata.layers")
            expr = adata.layers[layer][:, adata.var_names.get_loc(gene)]
        
        # Convert sparse matrix to dense array if necessary
        if issparse(expr):
            expr = expr.toarray().flatten()
        elif isinstance(expr, np.ndarray) and expr.ndim > 1:
            expr = expr.flatten()
        
        # Basic result dictionary
        result = {
            'gene': gene,
            'data_layer': layer if layer else 'X'
        }
        
        # Calculate Moran's I
        if stat_type in ['moran', 'both']:
            mi = Moran(expr, w, permutations=permutations, transformation=transformation)
            result.update({
                'moran_i': mi.I,
                'moran_pvalue': mi.p_sim,
                'moran_zscore': mi.z_sim,
            })
        
        # Calculate Geary's C
        if stat_type in ['geary', 'both']:
            gc = Geary(expr, w, permutations=permutations, transformation=transformation)
            result.update({
                'geary_c': gc.C,
                'geary_pvalue': gc.p_sim,
                'geary_zscore': gc.z_sim,
            })
        
        # Store result
        results.append(result)
    
    # Report skipped genes
    if skipped_genes:
        print(f"Warning: {len(skipped_genes)} genes were not found in adata.var_names and were skipped.")
        if len(skipped_genes) <= 10:
            print(f"Skipped genes: {', '.join(skipped_genes)}")
        else:
            print(f"First 10 skipped genes: {', '.join(skipped_genes[:10])}...")
    
    # Convert to DataFrame
    result_df = pd.DataFrame(results)
    
    # Save results to CSV if output path is specified
    if output_file is not None:
        # Handle output directory
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, output_file)
        else:
            output_path = output_file
        
        # Add .csv extension if not present
        if not output_path.endswith('.csv'):
            output_path += '.csv'
            
        # Save results
        result_df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")
    
    return result_df