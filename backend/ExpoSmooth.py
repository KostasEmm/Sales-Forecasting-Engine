import pandas as pd 
import numpy as np
import warnings
import matplotlib.pyplot as plt
from typing import Tuple 
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ValueWarning as SmValueWarning

class ETSModel:
    """
    Exponential Smoothing (ETS) forecasting model. 

    Expects:
        df_base: pd.DataFrame with columns 
        - 'date' : datetime, sorted ascending 
        - 'sales' : float

        df_future: pd.DataFrame with column
        - date: datetime, sorted ascending
    
    The evaluate() method returns (df_with_predictions, mape).
    """

    def __init__(
        self,
        trend: str = 'add',
        seasonal: str = 'add',
        seasonal_periods: int = 7
    ):
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods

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
        # 1) Prepare historical series with daily frequency
        df_hist = df_base[['date','sales']].copy()
        df_hist['date'] = pd.to_datetime(df_hist['date'], errors='raise')
        df_hist = df_hist.sort_values('date').set_index('date')
       

        # 2) Extraxt the sales series and clean
        endog = df_hist['sales'].astype(float)
        endog = endog.replace([np.inf, - np.inf], np.nan).dropna()

        # 3) Determine horizon and split
        h = len(df_future)
        if h < len(endog):
            split = -h
            train_series = endog.iloc[:split]
            val_series = endog.iloc[split:]
        else:
            train_series = endog
            val_series = None
        
        # 4) Fits ETS on training data
        with warnings.catch_warnings():
            # Supress convergence or freq warning
            warnings.filterwarnings("ignore")
            try:
                fit1 = ExponentialSmoothing(
                    train_series,
                    trend = self.trend,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods
                ).fit(optimized=True)
            except Exception as e:
                raise RuntimeError(f"ETS fit failed: {e}")
        
        # Validate and compute MAPE
        mape = float('nan')
        if val_series is not None:
            try:
                val_pred = fit1.forecast(steps=h)
            except Exception:
                val_pred = fit1.predict(start=val_series.index[0],
                                        end = val_series.index[-1])
            y_true = val_series.values
            y_pred = val_pred.values if hasattr(val_pred, 'values') else np.asarray(val_pred)
            mape = self._mape(y_true, y_pred)
        
        # 6) Retrain on full history
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",
                                    message="A date index has been provided, but it has no associated frequency information")
            warnings.filterwarnings(
                "ignore",
                message="No supported index is available. Prediction results will be given with an index beginning at 'start'"
            )
            warnings.filterwarnings("ignore", category=SmValueWarning)

            fit_full = ExponentialSmoothing(
                endog,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods
            ).fit(optimized=True)
        
        # 7) Forecast future
        df_fut = df_future.copy()
        df_fut['date'] = pd.to_datetime(df_fut['date'], errors='raise')
        df_fut = df_fut.sort_values('date').reset_index(drop=True)

        try:
            fut_pred = fit_full.forecast(steps=h)
        except Exception:
            last_date = df_hist.index[-1]
            idx = pd.date_range(last_date + pd.Timedelta(days=1), periods=h, freq='D')
            fut_pred = pd.Series(
                fit_full.predict(start=idx[0], end=idx[-1]).values,
                index = idx
            )
        
        # 8) Build output DataFrame
        df_out = df_fut.copy()
        df_out['predicted_sales'] = np.asarray(fut_pred)

        # 9) Print to terminal 
        print("\n -------ETS FORECAST--------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("------------------------------\n")


        return df_out, mape
