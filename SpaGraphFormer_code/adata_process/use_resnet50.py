import os
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
from sklearn.decomposition import PCA

def extract_features(adata, batch_size, random_seed):
    """
    从图像切片中提取ResNet50特征并进行PCA降维
    
    参数:
    adata -- AnnData对象，包含图像路径信息
    batch_size -- 批处理大小
    random_seed -- 随机种子，影响PCA结果的随机性
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载预训练模型
    model = models.resnet50(pretrained=True)
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval()
    model.to(device)

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    all_features = []
    
    for i in range(0, len(adata), batch_size):
        batch_paths = adata.obs['tile_path'].iloc[i:i+batch_size]
        batch_images = []
        
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                img_tensor = preprocess(img)
                batch_images.append(img_tensor)
            except Exception as e:
                print(f"处理图像 {path} 时出错: {e}")
                continue
        
        if not batch_images:
            continue
            
        batch_tensor = torch.stack(batch_images).to(device)
        
        with torch.no_grad():
            batch_features = model(batch_tensor)
            batch_features = batch_features.squeeze(-1).squeeze(-1)
            
        all_features.extend(batch_features.cpu().numpy())
        
        print(f"已处理 {len(all_features)}/{len(adata)} 个图像")
        
    adata.obsm['X_morphology_raw'] = np.array(all_features)

    pca = PCA(n_components=64, random_state=random_seed)
    morphology_pca = pca.fit_transform(adata.obsm['X_morphology_raw'])
    adata.obsm['X_morphology_pca'] = morphology_pca
    
    return adata