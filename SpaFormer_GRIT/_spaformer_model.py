import torch
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import GNNPreMP
from torch_geometric.graphgym.models.layer import (new_layer_config, BatchNorm1dNode)
from torch_geometric.graphgym.register import register_network

@register_network('GritTransformer')
class GritTransformer(torch.nn.Module):
    '''
    GritTransformer (Graph Inductive Bias Transformer)
    '''
    def __init__(self, dim_in, dim_out=None, config=None):
        """
        Args:
            dim_in: 输入特征维度（这里考虑为直接进入模型，即3000维度，让预处理的GNN降维）
            config: 配置对象，包含模型超参数
        """
        super().__init__()
        
        self.dim_in = dim_in
        self.cfg = config if config is not None else cfg
        
        # 预处理层 (可选)
        if self.cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(
                dim_in, self.cfg.gnn.dim_inner, self.cfg.gnn.layers_pre_mp)
            
            dim_in = self.cfg.gnn.dim_inner
        
        global_model_type = self.cfg.gt.get('layer_type', "GritTransformer")
        TransformerLayer = register.layer_dict.get(global_model_type)
        
        # 构建Transformer层
        layers = []
        for l in range(self.cfg.gt.layers):  # 循环创建多个transformer层
            layers.append(TransformerLayer(
                in_dim=self.cfg.gt.dim_hidden,
                out_dim=self.cfg.gt.dim_hidden,
                num_heads=self.cfg.gt.n_heads,
                dropout=self.cfg.gt.dropout,
                act=self.cfg.gnn.act,
                attn_dropout=self.cfg.gt.attn_dropout,
                layer_norm=self.cfg.gt.layer_norm,
                batch_norm=self.cfg.gt.batch_norm,
                residual=True,
                norm_e=self.cfg.gt.attn.norm_e,
                O_e=self.cfg.gt.attn.O_e,
                cfg=self.cfg.gt,
            ))
        
        self.layers = torch.nn.Sequential(*layers)
    
    def forward(self, batch):
        """
        Args:
            batch: 包含图数据的PyG批次对象
            
        Returns:
            batch: 处理后的批次对象，其中batch.x为节点特征
        """
        # 应用预处理层 (如果存在)
        if hasattr(self, 'pre_mp'):
            batch = self.pre_mp(batch)
        
        batch = self.layers(batch)
    
        return batch # 最终直接提取batch.x，然后使用pp.neighbors就行，这里的batch.x，就是SpaVAE里面的qz