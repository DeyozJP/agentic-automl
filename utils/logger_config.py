import os
import logging
import sys

def setup_logger(
        name: str=__name__, 
        log_file: str="apps.text", 
        level: int=logging.INFO):
    """Function to setup a logger with specified name, log file, and level."""

    # Create folder to store the logs in the logs directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(base_dir)
    # Create a new folder name `logs` in the main project directory
    logs_dir = os.path.join(root_dir, "logs")
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)

    log_path = os.path.join(logs_dir, log_file)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:

        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # File handler 
        filehandler = logging.FileHandler(log_path)
        filehandler.setFormatter(formatter)
        logger.addHandler(filehandler)

        # Console handler
        consolehandler = logging.StreamHandler(sys.stdout)  
        consolehandler.setFormatter(formatter)
        logger.addHandler(consolehandler)

        # Avoid logging duplication
        logger.propagate = False

    return logger

if __name__ == "__main__":
    logger = setup_logger()
    logger.info("Logger has been set up successfully.")

