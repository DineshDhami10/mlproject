import sys
import os

import pickle
import dill
from logger import logging
from exception import CustomException, error_message_detail
from sklearn.metrics import r2_score

def save_object(file_path, obj):
    try:
        dir_file = os.path.dirname(file_path)

        os.makedirs(dir_file, exist_ok=True)
        
        with open(dir_file, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        logging.info(error_message_detail(e,sys))
        raise CustomException(e,sys)

def evaluate_models(X_train, y_train, X_test, y_test, models):
    try:
        report = {}

        for i in range(len(list(models))):
            model = list(models.values())[i]

            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)

            report[list(model.key())[i]] = test_model_score
            
        return report
    except Exception as e:
        logging.info(error_message_detail(e,sys))
        raise CustomException(e,sys)