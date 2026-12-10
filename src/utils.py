import sys
import os

import pickle
import dill
from logger import logging
from exception import CustomException, error_message_detail

def save_object(file_path, obj):
    try:
        dir_file = os.path.dirname(file_path)

        os.makedirs(dir_file, exist_ok=True)
        
        with open(dir_file, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        logging.info(error_message_detail(e,sys))
        raise CustomException(e,sys)