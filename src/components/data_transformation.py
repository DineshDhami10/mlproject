import pandas as pd
import numpy as np
import sys
import os
from dataclasses import dataclass
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from src.exception import CustomException, error_message_detail
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig():
    preprocessing_obj_file_path:str = os.path.join("artifacts", "preprocessing.pkl")

class DataTranformation():
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_tranformer_object(self):
        try:
            numerical_columns =["reading score", "writing score"]
            categorical_columns=["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("standard", StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehotencoder", OneHotEncoder()),
                    ("standard", StandardScaler(with_mean=False))
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipelines", num_pipeline, numerical_columns),
                    ("cat_pipelines", cat_pipeline, categorical_columns)
                ]
            )
            return preprocessor

        except Exception as e:
            logging.error(error_message_detail(e, sys))
            raise CustomException(e, sys)

    def initiate_data_tranformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read Train and Test file")

            preprocessing_obj = self.get_data_tranformer_object()
            logging.info("Get Preprocessing Object")

            target_columns = "math score"
            numeric_columns = ["reading score", "writing score"]

            train_features_df = train_df.drop(columns=target_columns)
            train_target_df = train_df[target_columns]

            test_features_df = test_df.drop(columns=target_columns)
            test_target_df = test_df[target_columns]

            logging.info("Applying preprocessing object on training dataframe and testing dataframe.")

            train_features_arr = preprocessing_obj.fit_transform(train_features_df)
            test_features_arr = preprocessing_obj.transform(test_features_df)

            train_arr = np.concatenate((train_features_arr, np.array(train_target_df).reshape(-1,1)), axis=1)
            test_arr = np.concatenate((test_features_arr, np.array(test_target_df).reshape(-1, 1)), axis=1)

            save_object(
                self.data_transformation_config.preprocessing_obj_file_path,
                preprocessing_obj
            )

            logging.info("Save preprocessing Object!!")

            return (train_arr, test_arr, self.data_transformation_config.preprocessing_obj_file_path)

        except Exception as e:
            logging.error(error_message_detail(e,sys))
            raise CustomException(e,sys)