import logging
import os
from datetime import datetime

LOG_FILE = f"log_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
logs_path = os.path.join(os.getcwd(),"logs",LOG_FILE)
os.makedirs(exist_ok=True,name=logs_path)

LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE_PATH,
    level=logging.INFO,
    format="[ %(asctime)s ] %(levelname)s | %(name)s: %(lineno)s | %(message)s",
    datefmt= "%Y-%m-%dT%H:%M:%SZ"
)
