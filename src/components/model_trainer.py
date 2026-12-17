import os
import sys

import pandas as pd
import numpy as np
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

from logger import logging
from exception import CustomException, error_message_detail
from utils import evaluate_models, save_object

@dataclass
class ModelTrainerConfig:
    model_trained_file_path:str = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_arr, test_arr, preprocessor_path):
        try:
            X_train, y_train, X_test, y_test = (
                train_arr[:,:-1],
                train_arr[:, -1],
                test_arr[:,:-1],
                test_arr[:,-1]
            )
            models = {
                "Linear Regression": LinearRegression(),
                "SVR": SVR(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(),
                "XGBoost": XGBRegressor(),
                "Ada Boost":AdaBoostRegressor(),
                "Gradient Boost": GradientBoostingRegressor(),
                "K Neighbors":KNeighborsRegressor()
            }

            model_report:dict = evaluate_models(X_train,y_train, X_test, y_test, models)

            best_model_score = max(sorted(model_report.values()))

            best_model_name = list(model_report.keys())[model_report.values().index(best_model_score)]

            best_model = models[best_model_name]

            if best_model_score <0.6:
                logging.error("No Best Model found")
                raise CustomException("No Best Model found")

            save_object(self.model_trainer_config.model_trained_file_path, best_model)

            predicted = best_model.predict(X_test)
            r2_square = r2_score(y_test, predicted)

            return r2_square

        except Exception as e:
            logging.error(error_message_detail(e,sys))
            CustomException(e,sys)
