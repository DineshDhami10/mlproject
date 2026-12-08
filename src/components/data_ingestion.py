import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustromException, error_message_detail
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    train_data_path = os.path.join("artifacts", "train_data")
    test_data_path = os.path.join("artifacts", "test_data")
    raw_data_path = os.path.join("artifacts", "raw_data")

class DataIngestion:
    def __init__(self):
        self.data_artifacts = DataIngestionConfig()

    def initialize_data_ingestion(self):
        try:
            logging.info("Data Ingestion Started!!!")
            df = pd.read_csv("notebook\data\StudentsPerformance.csv")
            os.makedirs(self.data_artifacts.raw_data_path, exist_ok = True)
            df.to_csv(os.path.join(self.data_artifacts.raw_data_path,"raw_data.csv"), index=False, header=True)
            logging.info("Created raw_data.csv file and save Raw data.")
            train_set, test_set  = train_test_split(df, train_size = 0.8, test_size = 0.2, random_state = 42)
            logging.info("Train Test split completed")
            os.makedirs(self.data_artifacts.train_data_path, exist_ok = True)
            os.makedirs(self.data_artifacts.test_data_path, exist_ok = True)
            train_set.to_csv(os.path.join(self.data_artifacts.train_data_path,"train_data.csv"), index = False)
            test_set.to_csv(os.path.join(self.data_artifacts.test_data_path,"test_data.csv"), index = False)
            logging.info("Saved train_data.csv and test_data.csv")
            return (train_set, test_set)
        except Exception as e:
            logging.error(error_message_detail(e, sys))
            raise CustromException(e, sys)