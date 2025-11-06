import numpy as np 
import pandas as pd 
from scipy.stats import chi2
from typing import List, Tuple, Optional

def detect_and_remove_outliers(prepped_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove multivariate outliers using Mahalanobis distance.

    Parameters
    ----------
    prepped_df: pd.DataFrame
        Must contain at least these numeric columns:
            ['sales','bookings','temperature']

    Returns
    -------
    cleared_df: pd.DataFrame
        A copy of prepped_df with outliers rows removed.
    """

    df = prepped_df.copy()
    orig_count = len(df) 

    # 1) Select the features for outlier detection
    features = ['sales','bookings','temperature']
    X = df[features].values

    # 2) Compute the mean and covariance
    mean_vec = X.mean(axis=0)
    cov = np.cov(X, rowvar = False)
    # regularise if singular
    try:
        inv_cov = np.linalg.inv(cov)
    except:
        cov += np.eye(cov.shape[0]) * 1e-6
        inv_cov = np.linalg.inv(cov)
    
    # 3) Compute Mahalanobis distance for each row
    def m_dist(x):
        delta = x - mean_vec
        return np.sqrt(delta @ inv_cov @ delta.T)
    dists = np.apply_along_axis(m_dist, 1, X)

    # 4) Determine threshold at 95th percentile
    k = len(features)
    threshold = np.sqrt(chi2.ppf(0.95, df=k))

    # 5) Flag and remove outliers
    mask = dists <= threshold
    cleared_df = df.loc[mask].reset_index(drop=True)
    removed = orig_count - len(cleared_df)
    print(f"\n[OUTLIER REMOVAL] removed {removed} rows (from {orig_count} to {len(cleared_df)})")

    return cleared_df