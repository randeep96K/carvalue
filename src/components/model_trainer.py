import os
import sys
from dataclasses import dataclass
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logger
from src.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logger.info("Splitting arrays into features and target")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test,  y_test  = test_array[:, :-1],  test_array[:, -1]

            models = {
                "Linear Regression": LinearRegression(),
                "Ridge":             Ridge(),
                "Lasso":             Lasso(),
                "Decision Tree":     DecisionTreeRegressor(random_state=42),
                "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
                "AdaBoost":          AdaBoostRegressor(n_estimators=100, random_state=42),
                "XGBoost":           XGBRegressor(
                                         n_estimators=100,
                                         learning_rate=0.1,
                                         max_depth=6,
                                         random_state=42,
                                         verbosity=0,
                                     ),
            }

            print("\n" + "=" * 50)
            print("MODEL TRAINING")
            print("=" * 50)
            model_report = evaluate_models(X_train, y_train, X_test, y_test, models)

            best_model_name = max(model_report, key=model_report.get)
            best_score      = model_report[best_model_name]
            best_model      = models[best_model_name]

            logger.info(f"Best model: {best_model_name} | R²={best_score:.4f}")

            if best_score < 0.6:
                raise CustomException("No model achieved R² >= 0.6 — check data quality", sys)

            save_object(self.config.trained_model_file_path, best_model)
            logger.info("Best model saved → artifacts/model.pkl")

            final_r2 = r2_score(y_test, best_model.predict(X_test))
            return final_r2, best_model_name, model_report

        except Exception as e:
            raise CustomException(e, sys)
