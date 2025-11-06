# backend/cnn.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
from PIL import Image
from typing import Tuple
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Flatten, Dense
from tensorflow.keras.utils import model_to_dot

class CNNModel:
    """
    1D-CNN forecasting model using exogenous features.

    Expects:
      df_base: pd.DataFrame with columns
        - 'date'       : datetime
        - 'sales'      : float
        - 'bookings'   : numeric
        - 'day_code'   : numeric
        - 'temp_code'  : numeric
        - 'event_code' : numeric

      df_future: pd.DataFrame with columns
        - 'date'       : datetime
        - 'bookings'   : numeric
        - 'day_code'   : numeric
        - 'temp_code'  : numeric
        - 'event_code' : numeric

    The evaluate() method returns:
      - A DataFrame identical to df_future plus a 'predicted_sales' column
      - A float MAPE value (%) computed on the hold-out segment.
      - It also pops up:
         1) In-sample fit plot (actual vs fitted)
         2) The model architecture diagram
    """

    def __init__(
        self,
        lookback: int = 14,
        filters: int = 32,
        kernel_size: int = 3,
        epochs: int = 20
    ):
        # Number of past days to use for each input sample
        self.lookback = lookback
        # Number of convolutional filters
        self.filters = filters
        # Convolution kernel size (in time steps)
        self.kernel_size = kernel_size
        # Training epochs
        self.epochs = epochs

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
        # 1) Sort history and capture dates
        df_hist    = df_base.copy().sort_values('date').reset_index(drop=True)
        dates_hist = df_hist['date']

        # 2) Extract exogenous features & target
        exog_cols = ['bookings','day_code','temp_code','event_code']
        X_exog    = df_hist[exog_cols].astype(float).values
        y_raw     = df_hist['sales'].astype(float).values.reshape(-1,1)

        n = len(y_raw)
        if n <= self.lookback:
            raise ValueError(f"Not enough data ({n}) for lookback={self.lookback}")

        # 3) Scale exogenous features
        scaler_exog = MinMaxScaler()
        X_exog_scaled = scaler_exog.fit_transform(X_exog)

        # 4) Scale target
        scaler_y      = MinMaxScaler()
        y_scaled      = scaler_y.fit_transform(y_raw).flatten()

        # 5) Build sliding windows
        X, Y = [], []
        for i in range(self.lookback, n):
            X.append(X_exog_scaled[i-self.lookback:i])  # (lookback, n_features)
            Y.append(y_scaled[i])
        X = np.array(X)  # shape (n-lookback, lookback, n_features)
        Y = np.array(Y)

        # 6) Split into train/validation
        h = len(df_future)
        if h < len(Y):
            train_X, train_y = X[:-h], Y[:-h]
            val_X,   val_y   = X[-h:],  Y[-h:]
        else:
            train_X, train_y = X, Y
            val_X = val_y = None

        # 7) Build & train CNN
        model = Sequential(name="Sales_CNN")
        model.add(Conv1D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            activation='relu',
            input_shape=(self.lookback, X.shape[2]),
            name="Conv1D"
        ))
        model.add(Flatten(name="Flatten"))
        model.add(Dense(1, name="Output"))
        model.compile(optimizer='adam', loss='mse')
        model.fit(train_X, train_y, epochs=self.epochs, verbose=0)

        # 8) Validate & compute MAPE
        mape = float('nan')
        if val_X is not None:
            y_pred_val_scaled = model.predict(val_X, verbose=0).flatten()
            y_pred_val_raw    = scaler_y.inverse_transform(
                                   y_pred_val_scaled.reshape(-1,1)
                               ).flatten()
            y_val_raw         = y_raw[-h:].flatten()
            mape = self._mape(y_val_raw, y_pred_val_raw)

        # 9) Retrain on full history
        model.fit(X, Y, epochs=self.epochs, verbose=0)


        # 10) Prepare future exogenous inputs
        df_fut       = df_future.copy().sort_values('date').reset_index(drop=True)
        X_fut_exog   = df_fut[exog_cols].astype(float).values
        X_fut_scaled = scaler_exog.transform(X_fut_exog)

        # 11) Iteratively forecast each future day
        # build all future windows at once
        combined = np.vstack([X_exog_scaled, X_fut_scaled])
        future_windows = []
        for j in range(h):
            idx = n + j
            window = combined[idx - self.lookback:idx]
            future_windows.append(window)
        future_X = np.stack(future_windows, axis = 0) # shape (h, lookback, n_features)

        # single predict call - no retracing
        pred_scaled = model.predict(future_X, verbose=0).flatten()
        pred_raw = scaler_y.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
        preds_raw = list(pred_raw)
        
        # 12) Build output DataFrame
        df_out = df_fut.copy()
        df_out['predicted_sales'] = preds_raw

        # 14) Print to terminal
        print("\n---------[CNN FORECAST]---------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("--------------------------------\n")

        return df_out, mape
