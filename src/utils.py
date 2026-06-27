import os
import sys
import pickle
from sklearn.metrics import r2_score

from src.exception import CustomException
from src.logger import logger


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models):
    """Train each model and return R² scores."""
    try:
        report = {}
        for name, model in models.items():
            print(f"  ⏳ Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            report[name] = r2
            print(f"  ✅ {name}: R² = {r2:.4f}")
        return report
    except Exception as e:
        raise CustomException(e, sys)
