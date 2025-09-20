import numpy as np
import rpy2.robjects as robjects
import rpy2.robjects.numpy2ri
from rpy2.robjects.numpy2ri import activate
rpy2.robjects.numpy2ri.activate()
robjects.r.library("mclust")


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb_pca', seed=42):
    """
    使用R语言的mclust包对AnnData对象进行聚类分析
    
    参数:
    adata (AnnData): 包含单细胞数据的AnnData对象
    num_cluster (int): 要创建的聚类数量
    modelNames (str): mclust使用的模型类型，默认为'EEE'
    used_obsm (str): 用于聚类的数据矩阵名称，默认为'emb_pca'
    seed (int): 随机数生成器的种子值，默认为42
    
    返回:
    AnnData: 包含聚类结果的更新后的AnnData对象
    """
    r_random_seed = robjects.r['set.seed']
    r_random_seed(seed)
    
    rmclust = robjects.r['Mclust']
    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])
    
    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata