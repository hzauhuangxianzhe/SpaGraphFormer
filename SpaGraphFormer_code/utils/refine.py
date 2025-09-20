import pandas as pd
from sklearn.neighbors import NearestNeighbors
from natsort import natsorted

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