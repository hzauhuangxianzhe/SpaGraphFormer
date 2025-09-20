# SpaFormer/model/divergence.py
import torch
import torch.nn.functional as F

def kl_divergence_loss(preds, target):
    """
    计算KL散度损失，用于优化聚类
    
    参数:
        preds: 模型预测的概率分布（通常需要先经过log_softmax）
        target: 目标概率分布（通常需要先经过softmax）
        
    返回:
        计算得到的KL散度损失
    """
    preds = torch.log_softmax(preds, dim=1)
    target = torch.softmax(target, dim=1)
    loss = F.kl_div(preds, target, reduction='batchmean')
    return loss