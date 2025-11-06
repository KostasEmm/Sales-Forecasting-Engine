import pandas as pd 
from typing import Dict, Optional

def adjust_sales_for_inflation(coded_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adjust the 'sales' column in coded_df for inflation, returning prepped_df.

    Parameters
    ----------
    coded_df: pd.DataFrame
        Must contain at least ['date','sales',...] where 'date' is datetime-like.

    Returns
    -------
    prepped_df: pd.DataFrame
        Copy of coded_df with 'sales' replaced by inflation-adjusted values.
    """

    # Define year-to inflation% mapping and target base year
    inflation_rates = {
        2020: 0.0,
        2021: 2.3,
        2022: 10.5,
        2023: 7.1,
        2024: 3.9
    }
    base_year = 2024

    def cumulative_multiplier(year: int) -> float:
        m = 1.0
        # Multiply through each subsequent year up to base_year
        for y in range(year + 1, base_year +1):
            rate = inflation_rates.get(y, 0.0)
            m *= (1 + rate/100)
        return m
    
    # Work on a copy
    prepped_df = coded_df.copy()

    # ----Debug: show first 5 rows before inflation adjustment ----
    print("\n[INFLATION ADJUSTMENT] Before:")
    print(prepped_df[['date','sales']].head().to_string(index=False))
    print("--------------------------------")

    # Ensure 'date' is datetime
    prepped_df['date'] = pd.to_datetime(prepped_df['date'], errors='raise')

    # Apply multiplier to the 'sales' column
    prepped_df['sales'] = prepped_df.apply(
        lambda row: row['sales'] * cumulative_multiplier(row['date'].year),
        axis=1
    )

    # -----DEBUG: show first 5 rows after inflation adjustment ------
    print("\n[INFLATION ADJUSTMENT] After:")
    print(prepped_df[['date','sales']].head().to_string(index=False))
    print("-------------------------------")

    return prepped_df