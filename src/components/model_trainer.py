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

from src.logger import logging
from src.exception import CustomException, error_message_detail
from src.utils import evaluate_models, save_object

@dataclass
class ModelTrainerConfig:
    model_trained_file_path:str = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_arr, test_arr, preprocessor_path):
        try:
            logging.info("Train Test Split")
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

            params = {
                "Linear Regression" :{},
                "Ada Boost": {},
                "K Neighbors": {},
                # "SVR":{},
                "SVR": {
                    "degree": [3, 5, 7]
                },
                "Decision Tree":{
                    "criterion":["absolute_error","friedman_mse", "poisson", "squared_error"], 
                    "max_features":["log2","sqrt"]                        
                },
                "Random Forest":{
                    "criterion":["squared_error","poisson","friedman_mse","absolute_error"],
                    "max_features":["sqrt","log2"],
                    "n_estimators": [6, 36, 50, 80, 100, 126, 256]
                },
                "XGBoost":{
                    "n_estimators":[50,100, 125, 150],
                    "learning_rate":[0.05, 0.075,0.125]            
                },
                "Gradient Boost": {
                    "learning_rate":[0.02, 0.05, 0.075, 0.125],
                    "criterion":["friedman_mse","squared_error"],
                    "n_estimators":[50, 75, 100, 125, 150, 175]
                }
            }
            logging.info("All model evaluate")
            model_report:dict = evaluate_models(X_train,y_train, X_test, y_test, models, param=params)
            logging.info("All model evaluated Successfully.")
            logging.info("Captured Model name and r2_score of X_train prediction data.")

            best_model_score = max(sorted(model_report.values()))
            logging.info("Best Model Score:{0}".format(best_model_score))

            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            logging.info("Best Model Score:{0}".format(best_model_name))

            best_model = models[best_model_name]

            if best_model_score <0.6:
                logging.error("No Best Model found")
                raise CustomException("No Best Model found")

            save_object(self.model_trainer_config.model_trained_file_path, best_model)

            predicted = best_model.predict(X_test)
            logging.info("y_hat_test/Prediction of Test data: {0}".format(predicted))
            r2_square = r2_score(y_test, predicted)
            logging.info("Return R2 Score of X_test:: y_hat_test: {0}".format(r2_square))

            return r2_square

        except Exception as e:
            logging.error(error_message_detail(e,sys))
            CustomException(e,sys)
