import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from scipy.stats import entropy

def hasAllViews(solution_dict:dict):
    return not np.any([item == [] for item in solution_dict.values()])

## Only for binary encodings
#def checkFeasibility(solution:list):
#    # Calculate the sum of elements along axis 1 (rows)
#    row_sums = np.sum(solution, axis = 1)
#
#    # Calculate the sum of elements along axis 0 (columns)
#    col_sums = np.sum(solution, axis = 0)
#   
#    # Check Rows
#    row_with_zeros = np.any(row_sums == 0)
#   
#    # Check Columns
#    col_with_zeros = np.any(col_sums == 0)
#
#    return not row_with_zeros and not col_with_zeros

# Calculate the kDN measure for a set of training instances, considering neighboring instances in itself
def kdn_score(X, y, k):
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='kd_tree', metric='euclidean').fit(X)
    _, indices = nbrs.kneighbors(X)
    neighbors = indices[:, 1:]
    diff_class = np.tile(y, (k, 1)).transpose() != y[neighbors]
    score = np.sum(diff_class, axis=1) / k
    return score, neighbors

    
# kDN estimation for a set of query instances, either by entropy-based or by mean-based estimation
def querySamplekDN(X, y, k, query_sample, kDN_setting = 'mean'):
    # Fit the Nearest Neighbors model to training data
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='kd_tree', metric='euclidean').fit(X)
    _, indices = nbrs.kneighbors(X)
    neighbors = indices[:, 1:]
    diff_class = np.tile(y, (k, 1)).transpose() != y[neighbors]

    # Obtaining the kDN for each training data instance
    score = np.sum(diff_class, axis=1) / k

    # Obtaining the nearest neighbors (in training data) of each test data instance
    _, query_nbrs_indices = nbrs.kneighbors(query_sample)
    query_nbrs = query_nbrs_indices[:, :-1]


    if kDN_setting == 'mean':
        
        # Estimates the test instance kDN as the average of its neighbors' kDN values
        estimate_query_kDN = np.mean([[score[_] for _ in neighbor_list] for neighbor_list in query_nbrs], axis = 1)

        return estimate_query_kDN
    

    elif kDN_setting == 'entropy':
        
        # Obtaining the entropy measure of neighbors' class distribution
        entropies = []

        for neigh_idxs in query_nbrs:
            neighbor_labels = pd.Series(y[neigh_idxs])
            label_dist = neighbor_labels.value_counts(normalize=True)
            ent = entropy(label_dist, base=2)
            entropies.append(ent)

        return np.array(entropies)

    else:
        raise ValueError("You should either input 'mean' or 'entropy' for argument 'kDN_setting'")

