import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException, error_message_detail
from dataclasses import dataclass
from src.components.data_transformation import DataTranformation
from src.components.model_trainer import ModelTrainer


@dataclass
class DataIngestionConfig:
    train_data_path:str = os.path.join("artifacts", "train_data.csv")
    test_data_path:str = os.path.join("artifacts", "test_data.csv")
    raw_data_path:str = os.path.join("artifacts", "raw_data.csv")

class DataIngestion:
    def __init__(self):
        self.data_artifacts = DataIngestionConfig()

    def initialize_data_ingestion(self):
        try:
            logging.info("Data Ingestion Started!!!")
            df = pd.read_csv("notebook\data\StudentsPerformance.csv")
            os.makedirs("artifacts", exist_ok = True)
            df.to_csv(self.data_artifacts.raw_data_path, index=False, header=True)
            logging.info("Created raw_data.csv file and save Raw data.")
            train_set, test_set  = train_test_split(df, test_size = 0.2, random_state = 42)
            logging.info("Train Test split completed")
            train_set.to_csv(self.data_artifacts.train_data_path, index = False, header = True)
            test_set.to_csv(self.data_artifacts.test_data_path, index = False, header = True)
            logging.info("Saved train_data.csv and test_data.csv")
            return (self.data_artifacts.train_data_path, self.data_artifacts.test_data_path)
        except Exception as e:
            logging.error(error_message_detail(e, sys))
            raise CustomException(e, sys)

if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data=obj.initialize_data_ingestion()

    data_transformation = DataTranformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_tranformation(train_path=train_data, test_path=test_data)

    modeltrainer = ModelTrainer()
    print(modeltrainer.initiate_model_trainer(train_arr=train_arr, test_arr=test_arr,preprocessor_path=_))