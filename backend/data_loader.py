import pandas as pd
from pathlib import Path

# The exact raw column names (case - insensitive) that must be present
REQUIRED_RAW = {
    'date',
    'day',
    'sales',
    'temperature',
    'special events',
    'number of bookings'
}

def load_dataset(input_path: str) -> pd.DataFrame:

    """
    1) Verifies that the file exists and is .xlsx/.xls/.csv.
    2) Reads it with pandas (preserving literal "None").
    3) Checks for the six required columns.
    4) Renames them to canonical keys:
        - 'date'                     ->     'date'
        - 'day'                      ->     'day'
        - 'sales'                    ->     'sales'
        - 'temperature               ->     'temperature'
        - 'special events'           ->     'special_events'
        - 'number of bookings'       ->     'bookings'
    5) Parses 'date' into a datetime.
    """

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError (f"No such file path: {path}")
    if path.suffix.lower() not in ('.xlsx', '.xls', '.csv'):
        raise ValueError("File must be .xlsx, .xls or .csv")
    
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, keep_default_na=False)
        else:
            df = pd.read_excel(path, engine='openpyxl', keep_default_na= False)
    except Exception as e:
        raise ValueError(f"Error reading file: {e}")
    
    # Lower-case & strip for validation, but remember the original names
    cols_map = {col.strip().lower(): col for col in df.columns}
    missing = REQUIRED_RAW - set(cols_map.keys())
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    
    # Build a rename map from the actual headers -> canonical keys
    rename_map = {
        cols_map['date']               : 'date',
        cols_map['day']                : 'day',
        cols_map['sales']              : 'sales',
        cols_map['temperature']        : 'temperature',
        cols_map['special events']     : 'special_event',
        cols_map['number of bookings'] : 'bookings',
    }

    df = df.rename(columns=rename_map)

    # Finally, parse date
    try:
        df['date'] = pd.to_datetime(df['date'], errors='raise')
    except Exception as e:
        raise ValueError(f"Error parsing 'date' column: {e}")
    
    return df 