import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX

class ARIMAXModel:
    """
    ARIMAX forecasting model.

    Expects:
        df_base: pd.DataFrame with columns
        - 'date'       : datetime64[ns], sorted ascending
        - 'sales'      : float64
        - 'bookings    : int
        - 'day_code'   : int
        - 'temp_code'  : int
        - 'event_code' : int

        df_future: pd.DataFrame with columns
        -'date'        : datetime64, sorted ascending
        -'booking'     : int
        -'day_code'    : int
        -'temp_code'   : int
        -'event_code'  : int

    Returns from evaluate():
        -DataFrame identical to df_future plus a 'predicted_sales' column
        -MAPE (%) computed on a hold-out split of df_base 
    """

    def __init__(
            self,
            order: Tuple[int,int,int] = (1, 1, 1),
            seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 0),
            enforce_stationarity: bool = False,
            enforce_invertibility: bool = False
    ): 
        self.order = order
        self.seasonal_order = seasonal_order
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        # Will hold the full-history model once trained

    @staticmethod
    def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def evaluate(
            self,
            df_base: pd.DataFrame,
            df_future: pd.DataFrame
    ) -> Tuple[pd.DataFrame, float]:
        
        #------- Prepare df_base ----------
        df_hist = df_base.copy()
        df_hist['date'] = pd.to_datetime(df_hist['date'], errors = 'raise')
        df_hist = df_hist.sort_values('date').set_index('date')


        # ensure numeric numpy arrays
        endog = df_hist['sales'].astype(float)
        exog = df_hist[['bookings','day_code','temp_code','event_code']].astype(float)

        # forecast horizon
        h = len(df_future)

        # ---- Train/Validation Split ----

        if h < len(endog):
            train_end = -h
            endog_train  = endog.iloc[:train_end]
            exog_train   = exog.iloc[:train_end]
            endog_val    = endog.iloc[train_end:]
            exog_val     = exog.iloc[train_end:]
        
        else:
            endog_train, exog_train = endog, exog
            endog_val = exog_val = None

        # ---- Fit ARIMAX on training data ----
        model = SARIMAX(
            endog_train,
            exog = exog_train,
            order = self.order,
            seasonal_order = self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility
        ).fit(disp=False)

        # ---- Validation Forecast & MAPE -----
        if endog_val is not None:
            try:
                val_pred = model.forecast(steps=h, exog= exog_val)
            except:
                val_pred = model.get_forecast(steps=h, exog=exog_val).predicted_mean
            y_true = endog_val.values
            y_pred = val_pred.values
            mape = self._mape(y_true, y_pred)
        
        else:
            mape = float('nan')
        
        # ---- Retrain on Full History -----
        full_model = SARIMAX(
            endog,
            exog=exog,
            order = self.order,
            seasonal_order = self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility
        ).fit(disp=False)

        # ----- Forecast Future -----
        df_fut = df_future.copy()
        df_fut['date'] = pd.to_datetime(df_fut['date'], errors='raise')
        df_fut = df_fut.sort_values('date')

        exog_fut = df_fut[['bookings','day_code','temp_code','event_code']].astype(float)
        try:
            fut_pred = full_model.forecast(steps=h, exog=exog_fut)
        except:
            fut_pred = full_model.get_forecast(steps=h, exog=exog_fut).predicted_mean
        
        df_out = df_fut.copy()
        df_out['predicted_sales'] = fut_pred.values

        # -------- Print to Terminal -----------
        print("\n----------[ARIMAX FORECAST]---------------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("---------------------------------------------")

        return df_out, mape



