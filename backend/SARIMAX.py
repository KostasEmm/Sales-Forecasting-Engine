# backend/sarimax.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from statsmodels.tsa.statespace.sarimax import SARIMAX

class SARIMAXModel:
    """
    SARIMAX forecasting model with seasonal components.

    Expects:
      df_base: pd.DataFrame with columns
        - 'date'       : datetime64[ns]
        - 'sales'      : float64
        - 'bookings'   : numeric
        - 'day_code'   : numeric
        - 'temp_code'  : numeric
        - 'event_code' : numeric

      df_future: pd.DataFrame with columns
        - 'date'       : datetime64[ns]
        - 'bookings'   : numeric
        - 'day_code'   : numeric
        - 'temp_code'  : numeric
        - 'event_code' : numeric

    The evaluate() method returns (df_with_predictions, mape).
    It also prints the horizon, forecast, and validation‐MAPE to the console.
    """

    def __init__(
        self,
        order: Tuple[int,int,int] = (1,1,1),
        seasonal_order: Tuple[int,int,int,int] = (1,1,1,7),
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility

    @staticmethod
    def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            return float('nan')
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    def evaluate(
        self,
        df_base: pd.DataFrame,
        df_future: pd.DataFrame
    ) -> Tuple[pd.DataFrame, float]:
        # ——— 1) Prepare historical index with daily freq ——————————————————
        df_hist = df_base.copy()
        df_hist['date'] = pd.to_datetime(df_hist['date'], errors='raise')
        df_hist = df_hist.sort_values('date').set_index('date').asfreq('D')

        # ——— 2) Extract endog and exog, cast to float ———————————————————
        endog = df_hist['sales'].astype(float)
        exog  = df_hist[['bookings','day_code','temp_code','event_code']].astype(float)

        # ——— 3) Drop any rows with NaN or infinite values ————————————
        mask = exog.notnull().all(axis=1) & np.isfinite(endog.values)
        endog = endog.loc[mask]
        exog  = exog.loc[mask]

        # ——— 4) Split train/validation —————————————————————————————
        h = len(df_future)
        if h < len(endog):
            split = -h
            endog_train, exog_train = endog.iloc[:split], exog.iloc[:split]
            endog_val,   exog_val   = endog.iloc[split:],   exog.iloc[split:]
        else:
            endog_train, exog_train = endog, exog
            endog_val = exog_val = None

        # ——— 5) Fit seasonal ARIMAX on training data ——————————————————
        model = SARIMAX(
            endog_train,
            exog=exog_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility
        ).fit(disp=False)

        # ——— 6) Validate and compute MAPE ——————————————————————————
        mape = float('nan')   # always defined
        if endog_val is not None:
            # debug print
            print(f"[SARIMAX] running validation on last {h} points")
            try:
                val_pred = model.forecast(steps=h, exog=exog_val)
            except Exception:
                val_pred = model.get_forecast(steps=h, exog=exog_val).predicted_mean
            # ensure numpy arrays
            y_true = endog_val.values
            y_pred = val_pred.values
            mape   = self._mape(y_true, y_pred)

        # ——— 7) Retrain on full history ————————————————————————————
        full_model = SARIMAX(
            endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility
        ).fit(disp=False)

        # ——— 8) Prepare future exog ——————————————————————————————
        df_fut = df_future.copy()
        df_fut['date'] = pd.to_datetime(df_fut['date'], errors='raise')
        df_fut = df_fut.sort_values('date')
        exog_fut = df_fut[['bookings','day_code','temp_code','event_code']].astype(float)

        if not exog_fut.notnull().all().all():
            raise ValueError("Future exogenous contains NaN or infinite values")

        # ——— 9) Forecast future ————————————————————————————————
        try:
            fut_pred = full_model.forecast(steps=h, exog=exog_fut)
        except Exception:
            fut_pred = full_model.get_forecast(steps=h, exog=exog_fut).predicted_mean

        # ——— 10) Build output ————————————————————————————————
        df_out = df_fut.copy()
        df_out['predicted_sales'] = fut_pred.values

        # ——— Print results to terminal ————————————————————————
        print("\n----------[SARIMAX FORECAST]---------------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("---------------------------------------------\n")

        
        return df_out, mape




