"""
Logging configuration for AI CAPTCHA Solver
Centralized logging setup with proper formatting and levels.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_dir: str = "logs",
    include_timestamp: bool = True
) -> logging.Logger:
    """
    Setup logging configuration for the application.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file name (if None, only console logging)
        log_dir: Directory for log files
        include_timestamp: Whether to include timestamp in log filename
        
    Returns:
        Configured logger instance
    """
    # Create logs directory if it doesn't exist
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("captcha_solver")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        if include_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_filename = f"{log_file}_{timestamp}.log"
        else:
            log_filename = f"{log_file}.log"
        
        file_path = log_path / log_filename
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(logging.DEBUG)  # File gets all levels
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"📝 Logging to file: {file_path}")
    
    return logger


def get_logger(name: str = "captcha_solver") -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class PerformanceLogger:
    """Context manager for logging performance metrics."""
    
    def __init__(self, operation_name: str, logger: Optional[logging.Logger] = None):
        self.operation_name = operation_name
        self.logger = logger or get_logger()
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"🚀 Starting {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.start_time:
            duration = datetime.now() - self.start_time
            self.logger.info(f"✅ Completed {self.operation_name} in {duration.total_seconds():.2f}s")
        
        if exc_type:
            self.logger.error(f"❌ {self.operation_name} failed: {exc_val}")


def log_model_info(logger: logging.Logger, model_info: dict):
    """
    Log model information in a structured format.
    
    Args:
        logger: Logger instance
        model_info: Dictionary containing model information
    """
    logger.info("🧠 Model Information:")
    for key, value in model_info.items():
        logger.info(f"  {key}: {value}")


def log_dataset_info(logger: logging.Logger, dataset_info: dict):
    """
    Log dataset information in a structured format.
    
    Args:
        logger: Logger instance
        dataset_info: Dictionary containing dataset information
    """
    logger.info("📊 Dataset Information:")
    for key, value in dataset_info.items():
        logger.info(f"  {key}: {value}")


def log_training_progress(logger: logging.Logger, epoch: int, total_epochs: int, 
                         train_loss: float, val_loss: float, train_acc: float, val_acc: float):
    """
    Log training progress in a structured format.
    
    Args:
        logger: Logger instance
        epoch: Current epoch
        total_epochs: Total number of epochs
        train_loss: Training loss
        val_loss: Validation loss
        train_acc: Training accuracy
        val_acc: Validation accuracy
    """
    progress = (epoch / total_epochs) * 100
    logger.info(f"📈 Epoch {epoch}/{total_epochs} ({progress:.1f}%) - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")


def log_inference_results(logger: logging.Logger, results: dict):
    """
    Log inference results in a structured format.
    
    Args:
        logger: Logger instance
        results: Dictionary containing inference results
    """
    logger.info("🎯 Inference Results:")
    for key, value in results.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")


# Example usage and testing
if __name__ == "__main__":
    # Setup logging
    logger = setup_logging(level="INFO", log_file="test_log")
    
    # Test different log levels
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")
    
    # Test performance logging
    with PerformanceLogger("Test Operation", logger):
        import time
        time.sleep(1)
    
    # Test structured logging
    model_info = {
        "Parameters": "1,234,567",
        "Architecture": "CNN with Residual Blocks",
        "Input Shape": "(40, 100, 1)",
        "Output Shape": "5 characters"
    }
    log_model_info(logger, model_info)
    
    dataset_info = {
        "Total Samples": "5,000",
        "Training Samples": "3,500",
        "Validation Samples": "750",
        "Test Samples": "750"
    }
    log_dataset_info(logger, dataset_info)
    
    print("✅ Logging test completed. Check logs/ directory for log files.")
