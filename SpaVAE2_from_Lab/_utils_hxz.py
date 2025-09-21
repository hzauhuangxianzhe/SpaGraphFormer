from typing import Tuple, Optional
import scanpy as sc
import anndata as ad
import uuid
from collections import deque

import random
import numpy as np
import torch
import os

from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder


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
                sc.tl.louvain(adata, resolution=resolution, random_state=random_state, key_added=temp_key)
            else:
                sc.tl.leiden(adata, resolution=resolution, random_state=random_state, key_added=temp_key,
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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def purity_score(y_true, y_pred):
    contingency_matrix = confusion_matrix(y_true, y_pred)
    return np.sum(np.max(contingency_matrix, axis=0)) / np.sum(contingency_matrix)