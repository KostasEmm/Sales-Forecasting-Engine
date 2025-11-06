import pandas as pd 
from typing import List

from backend.data_loader import load_dataset
from backend.feature_engineering import engineer_features
from backend.inflation_adjustment import adjust_sales_for_inflation
from backend.outlier_detection_removal import detect_and_remove_outliers

# The final set of expected columns, in order:
EXPECTED_COLUMNS: List[str] = [
    'date',
    'sales',
    'bookings',
    'day_code',
    'temp_code',
    'event_code'
] 

def create_base_dataset(path: str) -> pd.DataFrame:
    """
    Load raw data from Excel, then apply:
        1. Feature engineering
        2. adjust sales for inflation
        3. detect and remove outliers
    Returns a DataFrame with exactly EXPECTED_COLUMNS
    """
    # 1) Load & Validate raw
    df = load_dataset(path)

    # 2) Feature engineering (adds *_code columns)
    df = engineer_features(df)

    # 3) Inflation adjustment
    df = adjust_sales_for_inflation(df)

    # 4) Outlier Removal
    df = detect_and_remove_outliers(df)

    # 5) Drop original categorical/numeric columns no longer needed
    df = df.drop(columns=['day','temperature','special_event'])

    # 6) Final sanity checks
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"After preprocessing, missing columns: {missing}")
    
    # 7) Enforce dtypes
    df = df.astype({
        'date': 'datetime64[ns]',
        'sales': 'float64',
        'bookings': 'Int64',
        'day_code': 'Int64',
        'temp_code': 'Int64',
        'event_code': 'Int64'
    })

    # 8) Reorder columns
    return df[EXPECTED_COLUMNS]