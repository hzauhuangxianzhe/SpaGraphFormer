import numpy as np
from sklearn.metrics import confusion_matrix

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