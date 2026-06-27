import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logger
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip units from string columns and cast to float."""
        df = df.copy()
        # mileage: "23.1 kmpl" or "25.2 km/kg"  → 23.1
        df["mileage"] = (
            df["mileage"].astype(str).str.extract(r"([\d.]+)").astype(float)
        )
        # engine: "1197 CC" → 1197
        df["engine"] = (
            df["engine"].astype(str).str.extract(r"([\d.]+)").astype(float)
        )
        # max_power: "82 bhp" → 82  (sometimes " bhp" with no number → NaN)
        df["max_power"] = (
            df["max_power"].astype(str).str.extract(r"([\d.]+)").astype(float)
        )
        # seats: already float, just ensure
        df["seats"] = pd.to_numeric(df["seats"], errors="coerce")
        return df

    def get_data_transformer_object(self):
        try:
            numerical_cols = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
            categorical_cols = ["fuel", "seller_type", "transmission", "owner"]

            # Ordered from least → most desirable for ordinal encoding
            fuel_cats         = ["CNG", "LPG", "Diesel", "Petrol"]
            seller_cats       = ["Individual", "Dealer", "Trustmark Dealer"]
            transmission_cats = ["Manual", "Automatic"]
            owner_cats        = [
                "Fourth & Above Owner",
                "Third Owner",
                "Test Drive Car",
                "Second Owner",
                "First Owner",
            ]

            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
            ])

            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[fuel_cats, seller_cats, transmission_cats, owner_cats],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ])

            preprocessor = ColumnTransformer([
                ("num", num_pipeline, numerical_cols),
                ("cat", cat_pipeline, categorical_cols),
            ])

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df  = pd.read_csv(test_path)

            logger.info("Cleaning raw string columns (stripping units)")
            train_df = self._clean(train_df)
            test_df  = self._clean(test_df)

            target_col   = "selling_price"
            feature_cols = [
                "year", "km_driven", "fuel", "seller_type",
                "transmission", "owner", "mileage", "engine", "max_power", "seats",
            ]

            X_train = train_df[feature_cols]
            y_train = np.log1p(train_df[target_col])   # log-transform: handles skew

            X_test  = test_df[feature_cols]
            y_test  = np.log1p(test_df[target_col])

            preprocessor    = self.get_data_transformer_object()
            X_train_arr     = preprocessor.fit_transform(X_train)
            X_test_arr      = preprocessor.transform(X_test)

            train_arr = np.c_[X_train_arr, y_train.values]
            test_arr  = np.c_[X_test_arr,  y_test.values]

            save_object(self.config.preprocessor_obj_file_path, preprocessor)
            logger.info("Preprocessor saved → artifacts/preprocessor.pkl")

            return train_arr, test_arr, self.config.preprocessor_obj_file_path

        except Exception as e:
            raise CustomException(e, sys)
