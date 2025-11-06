# backend/gru.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
from PIL import Image
from typing import Tuple
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense
from tensorflow.keras.utils import model_to_dot

class GRUModel:
    """
    GRU forecasting model using exogenous features.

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
        - 'temp_code'   : numeric
        - 'event_code' : numeric

    The evaluate() method returns:
      - A DataFrame identical to df_future plus a 'predicted_sales' column
      - A float MAPE value (%) computed on the hold-out segment.
      - It also pops up two plots:
        1) In-sample fit (actual vs. fitted on historical data)
        2) The model architecture diagram
    """

    def __init__(
        self,
        lookback: int = 14,
        hidden_units: int = 50,
        epochs: int = 20
    ):
        # how many past days to use as input
        self.lookback = lookback
        # number of GRU units
        self.hidden_units = hidden_units
        # number of epochs for training
        self.epochs = epochs

    @staticmethod
    def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute Mean Absolute Percentage Error, ignoring zeros/invalids.
        """
        mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            return float('nan')
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    def evaluate(
        self,
        df_base: pd.DataFrame,
        df_future: pd.DataFrame
    ) -> Tuple[pd.DataFrame, float]:
        # 1) Sort historical data by date and keep dates for plotting
        df_hist    = df_base.copy().sort_values('date').reset_index(drop=True)
        dates_hist = df_hist['date']

        # 2) Extract exogenous features and raw target
        exog_cols  = ['bookings', 'day_code', 'temp_code', 'event_code']
        X_exog     = df_hist[exog_cols].astype(float).values
        y_raw      = df_hist['sales'].astype(float).values.reshape(-1,1)

        n = len(y_raw)
        if n <= self.lookback:
            raise ValueError(f"Not enough data ({n}) for lookback={self.lookback}")

        # 3) Scale exogenous features to [0,1]
        scaler_exog       = MinMaxScaler()
        X_exog_scaled     = scaler_exog.fit_transform(X_exog)

        # 4) Scale target to [0,1]
        scaler_y          = MinMaxScaler()
        y_scaled          = scaler_y.fit_transform(y_raw).flatten()

        # 5) Build sliding windows of inputs and targets
        X, Y = [], []
        for i in range(self.lookback, n):
            X.append(X_exog_scaled[i-self.lookback:i])  # shape (lookback, n_features)
            Y.append(y_scaled[i])                       # single scaled sales value
        X = np.array(X)  # shape (n-lookback, lookback, n_features)
        Y = np.array(Y)  # shape (n-lookback,)

        # 6) Split into train/validation based on horizon
        h = len(df_future)
        if h < len(Y):
            train_X, train_y = X[:-h], Y[:-h]
            val_X,   val_y   = X[-h:], Y[-h:]
        else:
            train_X, train_y = X, Y
            val_X = val_y = None

        # 7) Build & train the GRU network
        model = Sequential(name="Sales_GRU")
        model.add(GRU(self.hidden_units,
                      input_shape=(self.lookback, X.shape[2]),
                      name="GRU_Hidden"))
        model.add(Dense(1, name="Output"))
        model.compile(optimizer='adam', loss='mse')
        model.fit(train_X, train_y, epochs=self.epochs, verbose=0)

        # 8) Validate on hold-out and compute MAPE on raw scale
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
        df_fut     = df_future.copy().sort_values('date')
        X_fut_exog = df_fut[exog_cols].astype(float).values
        X_fut_scaled = scaler_exog.transform(X_fut_exog)

        # 11) Iteratively forecast each future day
        combined = np.vstack([X_exog_scaled, X_fut_scaled])
        preds_raw = []
        for j in range(h):
            idx   = n + j
            window = combined[idx-self.lookback:idx]
            p_s   = model.predict(window[np.newaxis,...], verbose=0).flatten()[0]
            p_raw = scaler_y.inverse_transform([[p_s]])[0,0]
            preds_raw.append(p_raw)

        # 12) Build output DataFrame
        df_out = df_fut.reset_index(drop=True)
        df_out['predicted_sales'] = preds_raw

        # 13) Print to terminal
        print("\n---------[GRU FORECAST]---------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("--------------------------------\n")


        return df_out, mape

