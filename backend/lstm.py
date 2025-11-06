import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import io
from PIL import Image
from typing import Tuple 
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import model_to_dot

class LSTMModel: 
    """
    LSTM forecasting model using exogenous features.

    Expects:
      df_base: pd.DataFrame with columns
            -'date'       : datetime
            -'sales'      : float
            -'bookings'   : numeric
            -'day_code'   : numeric
            -'temp_code'  : numeric
            -'event_code' : numeric
      
      df_future: pd.DataFrame with columns
            -'date': datetime
            -'bookings': numeric
            -'day_code': numeric
            -'temp_code': numeric
            -'event_code': numeric
      
      The evaluate() method returns:
            - A dataFrame identical to df_future plus a 'predicted_sales' column
            - A float MAPE value (%) computed on the hold-out segment.

    """

    def __init__(
            self,
            lookback: int = 14,
            hidden_units: int = 50,
            epochs: int = 20
    ):
        # Number of past days to use for each input sample
        self.lookback = lookback
        # Number of hidden units in the LSTM layer
        self.hidden_units = hidden_units
        # Training epochs for each hit
        self.epochs = epochs
    
    @staticmethod
    def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute Mean Absolute Percentage Error, ignoring zero or invalid values.
        """
        mask = (y_true !=0 ) & np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            return float('nan')
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def evaluate(
            self,
            df_base: pd.DataFrame,
            df_future: pd.DataFrame
    ) -> Tuple[pd.DataFrame, float]:
        # 1) Sort history by date
        df_hist = df_base.copy().sort_values('date')

        # 2) Extracts exogenous features and target
        exog_cols = ['bookings', 'day_code','temp_code','event_code']
        X_exog = df_hist[exog_cols].astype(float).values
        y_raw = df_hist['sales'].astype(float).values.reshape(-1, 1)

        n = len(y_raw)
        if n <= self.lookback:
            raise ValueError(f"Not enough data ({n}) for lookback={self.lookback}")
        
        # 3) Scale features to [0,1]
        scaler_exog = MinMaxScaler()
        X_exog_scaled = scaler_exog.fit_transform(X_exog)

        # 4) Scale target to [0,1]
        scaler_y = MinMaxScaler()
        y_scaled = scaler_y.fit_transform(y_raw).flatten()

        # —— DEBUG: show first 5 rows of the scaled dataset ——
        scaled_df = pd.DataFrame(
            X_exog_scaled, 
            columns=['bookings','day_code','temp_code','event_code']
        )
        scaled_df['sales_scaled'] = y_scaled
        print("\n[SCALED DATA SAMPLE] (first 5 rows)")
        print(scaled_df.head().to_string(index=False))
        print("---------------------------------------------------")

        # 5) Build sliding windows for (features, target)
        X, Y = [], []
        for i in range(self.lookback, n):
            X.append(X_exog_scaled[i-self.lookback:i]) # shape (lookback, n_features)
            Y.append(y_scaled[i])                      # scaled sales
        X = np.array(X)    # shape (n-lookback, lookback, n_features)
        Y = np.array(Y)    # shape (n - lookback,)

        # 6) Split into train/validation based on horizon
        h = len(df_future)
        if h < len(Y):
            train_X, train_y = X[:-h], Y[:-h]
            val_X, val_y     = X[-h:], Y[-h:]
        else:
            train_X, train_y = X, Y
            val_X = val_y = None
        
        # 7) Build & train the LSTM
        model = Sequential([
            LSTM(self.hidden_units, input_shape=(self.lookback, X.shape[2])),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(train_X, train_y, epochs = self.epochs, verbose=0)

        # 8) Validate & compute MAPE on raw scale
        mape = float('nan')
        if val_X is not None:
            y_pred_val_scaled = model.predict(val_X, verbose=0).flatten()
            # inverse-transform predictions to raw sales units
            y_pred_val_raw = scaler_y.inverse_transform(
                y_pred_val_scaled.reshape(-1,1)
            ).flatten()
            # extract true raw sales for validation period
            y_val_raw = y_raw[-h:].flatten()
            mape = self._mape(y_val_raw, y_pred_val_raw)
        
        # 9) Retrain on full history (features + scaled target)
        model.fit(X, Y, epochs = self.epochs, verbose=0)

        # 10) Prepare future exogenous inputs
        df_fut = df_future.copy().sort_values('date')
        X_fut_exog = df_fut[exog_cols].astype(float).values
        X_fut_scaled = scaler_exog.transform(X_fut_exog)

        # 11) Iteratively forecast each future day
        combined = np.vstack([X_exog_scaled, X_fut_scaled])
        preds_raw = []
        total = combined.shape[0]
        for j in range(h):
            idx = n + j
            window = combined[idx-self.lookback:idx] # last T days
            x_in = window[np.newaxis, :, :]          # shape (1, lookback, features)
            pred_scaled = model.predict(x_in, verbose=0).flatten()[0]
            pred_raw = scaler_y.inverse_transform([[pred_scaled]])[0,0]
            preds_raw.append(pred_raw)
        
        # 12) Build output DataFrame
        df_out = df_fut.reset_index(drop=True)
        df_out['predicted_sales'] = preds_raw

        # 13) Print to terminal
        print("\n---------[LSTM FORECAST]---------")
        print(f"Horizon: {h} days")
        print(df_out[['date','predicted_sales']].to_string(index=False))
        print(f"Validation MAPE: {mape:.2f}%")
        print("--------------------------------\n")

        return df_out, mape





