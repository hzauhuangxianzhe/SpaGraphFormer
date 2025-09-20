import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

def ari(adata, clustering_column='mclust', annotation_column='annotation'):
    """
    计算AnnData对象中聚类结果与真实标注之间的调整兰德指数(ARI)，
    自动处理缺失值。
    
    参数:
    ------
    adata : AnnData
        包含聚类结果和真实标注的AnnData对象
    clustering_column : str, 默认='mclust'
        AnnData.obs中存储聚类结果的列名
    annotation_column : str, 默认='annotation'
        AnnData.obs中存储真实标注的列名
        
    返回:
    ------
    float
        计算得到的ARI值
    """
    
    labels_true = adata.obs[annotation_column]
    labels_pred = adata.obs[clustering_column]
    
    mask = ~(pd.isna(labels_true) | pd.isna(labels_pred))
    
    
    filtered_true = labels_true[mask]
    filtered_pred = labels_pred[mask]
    

    ari = adjusted_rand_score(filtered_true, filtered_pred)
    
    return ari