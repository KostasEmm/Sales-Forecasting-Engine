import pandas as pd 
import numpy as np
from typing import Tuple, Dict

# Import model implementations
from backend.ARIMAX import ARIMAXModel
from backend.SARIMAX import SARIMAXModel
from backend.ExpoSmooth import ETSModel
from backend.lstm import LSTMModel
from backend.gru import GRUModel
from backend.cnn import CNNModel

class ModelManager:
    """
    Calls each model's own evaluate() to get predictions, mape,
    then returns the best one.
    """

    def __init__(self):
        self.models: Dict[str,object] = {
            'ARIMAX' : ARIMAXModel(),
            'SARIMAX': SARIMAXModel(),
            'ExpoSmooth': ETSModel(),
            'LSTM': LSTMModel(),
            'GRU': GRUModel(),
            'CNN': CNNModel()

        }
    
    def forecast_best(
            self,
            df_base: pd.DataFrame,
            df_future: pd.DataFrame
    ) -> Tuple[pd.DataFrame, float, str]:
        """
        Evaluate each model, pick the one with the lowest MAPE.

        Returns
        -------
        best_df: pd.DataFrame
            The df_future augmented with 'predicted_sales' by the best model.
        best_mape: float
            Lowest MAPE among all models.
        best_model_name: str
            Key of the model that achieved best_mape.
        """
        best_mape = float('inf')
        best_df = None
        best_model_name = None

        for name, model in self.models.items():
            preds_df, mape = model.evaluate(df_base, df_future)
            if mape < best_mape:
                best_mape = mape
                best_df = preds_df
                best_model_name = name
        
        if best_df is None:
            raise RuntimeError("No model produces a forecast")
        
        return best_df, best_mape, best_model_name