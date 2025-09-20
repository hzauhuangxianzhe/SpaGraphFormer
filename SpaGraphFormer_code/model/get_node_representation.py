# SpaFormer/model/get_node_representation.py
import torch
import numpy as np

def get_node_representation(model, data, seed=42):
    """
    获取模型的潜在表示
    
    参数:
        model: 已训练的模型
        data: PyG格式的数据
        seed: 随机种子，确保结果一致性
        
    返回:
        节点表示的NumPy数组
    """

    torch.manual_seed(seed)  # 确保每次运行结果一致
        
    model.eval()
    with torch.no_grad():
        node_representation = model(data)
    return node_representation.cpu().numpy()