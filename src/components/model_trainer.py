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

@dataclass
class ModelTrainerConfig:
    model_trained_file_path:str = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig.model_trained_file_path

    def train_model(self, train, test, preprocessor_path):
        try:
            pass
        except Exception as e:
            logging.error(error_message_detail(e,sys))
            CustomException(e,sys)
