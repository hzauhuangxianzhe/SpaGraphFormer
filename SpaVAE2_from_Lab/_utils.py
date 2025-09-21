# -*- coding: utf-8 -*-

import pandas as pd

from sklearn.neighbors import NearestNeighbors
from natsort import natsorted


def refine_spatial_domains(y_pred, coord, n_neighbors=6):
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(coord)
    distances, indices = nbrs.kneighbors(coord)
    indices = indices[:,1:]
    
    y_refined = pd.Series(index=y_pred.index, dtype='object')
    
    for i in range(y_pred.shape[0]):
        
        y_pred_count = y_pred[indices[i,:]].value_counts()
        
        if (y_pred_count.loc[y_pred[i]] < n_neighbors/2) and (y_pred_count.max() >= n_neighbors/2):
            y_refined[i] = y_pred_count.idxmax()
        else:
            y_refined[i] = y_pred[i]
    
    y_refined = pd.Categorical(
        values=y_refined.astype('U'),
        categories=natsorted(map(str, y_refined.unique())),
    )
    
    return y_refined



















