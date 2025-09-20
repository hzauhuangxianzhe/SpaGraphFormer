# SpaFormer/model/initialize_kmeans.py
import torch
from sklearn.cluster import KMeans

def initialize_kmeans(x, num_clusters, seed, device):
    """
    使用KMeans初始化聚类中心
    
    参数:
        x: 用于聚类的节点特征
        num_clusters: 聚类数量
        seed: 随机种子，确保可重复性
        device: 计算设备（CPU或GPU）
        
    返回:
        cluster_centers: 初始化的聚类中心
        y_pred: 初始聚类预测结果
    """
    kmeans = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    y_pred = kmeans.fit_predict(x.detach().cpu().numpy())
    cluster_centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float, device=device)
    return cluster_centers, y_pred