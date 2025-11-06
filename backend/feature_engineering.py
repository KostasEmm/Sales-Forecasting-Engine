import pandas as pd 

# 1) Day -> 1-7
DAY_MAPPING = {
        'Monday':    1,
        'Tuesday':   2,
        'Wednesday': 3,
        'Thursday':  4,
        'Friday':    5,
        'Saturday':  6,
        'Sunday':    7
}

# 2) Special Event -> -1, 0, 1
EVENT_MAPPING = {
        'None':      0,
        'Good for Business': 1,
        'Bad for Business': -1
}

# 3) Temp mapping for the Gui
WEATHER_MAPPING ={
    'Great'   : 2,
    'Good'    : 1,
    'Ok'      : 0,
    'Bad'     : -1,
    'Horrible': -2
}
def temp_to_code(t: float) -> int:
    if t <  0: return -2
    if t <  5: return -1
    if t < 10: return  0
    if t < 15: return  1
    return 2

def map_day_of_week(df: pd.DataFrame,
                    day_col: str = 'day',
                    out_col: str = 'day_code') -> pd.DataFrame:
    # Adds a numeric day-of-week column based on DAY_MAPPING
    df[out_col] = (
        df[day_col].map(lambda d: DAY_MAPPING.get(d, pd.NA)).astype('Int64')
    )
    return df

def map_special_event(df: pd.DataFrame,
                      event_col: str ='special_event',
                      out_col: str = 'event_code') -> pd.DataFrame:
    # Adds a numeric special-event column based on EVENT_MAPPING
    df[out_col] = (
        df[event_col]
        .map(lambda e: EVENT_MAPPING.get(e, pd.NA))
        .astype('Int64')
    )
    return df

def map_temperature_code(df: pd.DataFrame,
                         temp_col: str = 'temperature',
                         out_col: str = 'temp_code') -> pd.DataFrame:
    # Adds a temperature code column using temp_to_code
    df[out_col] = df[temp_col].apply(temp_to_code).astype(int)
    return df

# Full pipeline
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature-engineering steps in place and return the augmented DataFrame:
    - map the 'day' string to 'day_code'
    - map 'special_event' to 'event_code'
    - map 'temperature' to 'temp_code'
    """
    df = map_day_of_week(df)
    df = map_special_event(df)
    df = map_temperature_code(df)
    return df

