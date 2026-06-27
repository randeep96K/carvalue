import sys
import numpy as np
import pandas as pd

from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        self.model        = load_object("artifacts/model.pkl")
        self.preprocessor = load_object("artifacts/preprocessor.pkl")

    def predict(self, features: pd.DataFrame) -> float:
        try:
            data_scaled = self.preprocessor.transform(features)
            pred_log    = self.model.predict(data_scaled)
            pred_price  = np.expm1(pred_log)        # reverse log1p
            return float(pred_price[0])
        except Exception as e:
            raise CustomException(e, sys)


class CarData:
    """Maps web form inputs to a DataFrame the pipeline can consume."""

    def __init__(
        self,
        year: int,
        km_driven: int,
        fuel: str,
        seller_type: str,
        transmission: str,
        owner: str,
        mileage: float,
        engine: float,
        max_power: float,
        seats: int,
    ):
        self.year         = year
        self.km_driven    = km_driven
        self.fuel         = fuel
        self.seller_type  = seller_type
        self.transmission = transmission
        self.owner        = owner
        self.mileage      = mileage
        self.engine       = engine
        self.max_power    = max_power
        self.seats        = seats

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            return pd.DataFrame({
                "year":         [self.year],
                "km_driven":    [self.km_driven],
                "fuel":         [self.fuel],
                "seller_type":  [self.seller_type],
                "transmission": [self.transmission],
                "owner":        [self.owner],
                "mileage":      [self.mileage],
                "engine":       [self.engine],
                "max_power":    [self.max_power],
                "seats":        [self.seats],
            })
        except Exception as e:
            raise CustomException(e, sys)
