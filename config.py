"""
Configuration file for AI CAPTCHA Solver
Centralized configuration management for all components.
"""

import os
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Model architecture and training configuration."""
    # Image dimensions
    image_height: int = 40
    image_width: int = 100
    
    # CAPTCHA properties
    captcha_length: int = 5
    num_classes: int = 36  # A-Z + 0-9
    
    # Model architecture
    dropout_rate: float = 0.5
    learning_rate: float = 0.001
    batch_size: int = 32
    
    # Training parameters
    epochs: int = 50
    patience: int = 10
    validation_split: float = 0.1
    test_split: float = 0.2
    
    # Data augmentation
    enable_augmentation: bool = True
    augmentation_probability: float = 0.3


@dataclass
class DataConfig:
    """Data processing and generation configuration."""
    # Dataset paths
    images_dir: str = "dataset/images"
    labels_file: str = "dataset/labels.csv"
    preprocessed_dir: str = "dataset/preprocessed"
    
    # Dataset generation
    num_samples: int = 5000
    batch_size_generation: int = 100
    
    # Image processing
    interpolation_method: str = "INTER_AREA"  # OpenCV interpolation
    normalize_range: tuple = (0.0, 1.0)
    
    # Data augmentation parameters
    rotation_range: tuple = (-5, 5)
    zoom_range: tuple = (0.95, 1.05)
    brightness_range: tuple = (0.8, 1.2)
    noise_std: float = 0.01


@dataclass
class InferenceConfig:
    """Inference and deployment configuration."""
    # Model paths
    model_dir: str = "model"
    best_model_path: str = "model/best_model.h5"
    final_model_path: str = "model/model.h5"
    
    # Inference parameters
    batch_size_inference: int = 32
    confidence_threshold: float = 0.5
    
    # Output paths
    results_dir: str = "results"
    
    # Performance settings
    enable_gpu: bool = True
    memory_growth: bool = True


@dataclass
class AppConfig:
    """Application and demo configuration."""
    # Streamlit settings
    page_title: str = "AI CAPTCHA Solver"
    page_icon: str = "🤖"
    layout: str = "wide"
    
    # Demo settings
    max_test_images: int = 20
    sample_size_verification: int = 10
    
    # UI settings
    theme_primary_color: str = "#667eea"
    theme_secondary_color: str = "#764ba2"


class Config:
    """Main configuration class that combines all configs."""
    
    def __init__(self):
        self.model = ModelConfig()
        self.data = DataConfig()
        self.inference = InferenceConfig()
        self.app = AppConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'inference': self.inference.__dict__,
            'app': self.app.__dict__
        }
    
    def save_config(self, filepath: str = "config.json"):
        """Save configuration to JSON file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def load_config(self, filepath: str = "config.json"):
        """Load configuration from JSON file."""
        import json
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                config_dict = json.load(f)
            
            # Update configurations
            if 'model' in config_dict:
                for key, value in config_dict['model'].items():
                    if hasattr(self.model, key):
                        setattr(self.model, key, value)
            
            if 'data' in config_dict:
                for key, value in config_dict['data'].items():
                    if hasattr(self.data, key):
                        setattr(self.data, key, value)
            
            if 'inference' in config_dict:
                for key, value in config_dict['inference'].items():
                    if hasattr(self.inference, key):
                        setattr(self.inference, key, value)
            
            if 'app' in config_dict:
                for key, value in config_dict['app'].items():
                    if hasattr(self.app, key):
                        setattr(self.app, key, value)


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config


def setup_gpu_config():
    """Setup GPU configuration for TensorFlow."""
    import tensorflow as tf
    
    # Enable memory growth to avoid allocating all GPU memory
    if config.inference.memory_growth:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"✅ GPU memory growth enabled for {len(gpus)} GPU(s)")
            except RuntimeError as e:
                print(f"⚠️ GPU configuration error: {e}")
        else:
            print("ℹ️ No GPU devices found, using CPU")


def print_config_summary():
    """Print a summary of the current configuration."""
    print("🔧 Configuration Summary:")
    print(f"  📏 Image size: {config.model.image_width}x{config.model.image_height}")
    print(f"  🔤 CAPTCHA length: {config.model.captcha_length}")
    print(f"  📊 Dataset samples: {config.data.num_samples}")
    print(f"  🧠 Model epochs: {config.model.epochs}")
    print(f"  📦 Batch size: {config.model.batch_size}")
    print(f"  🎯 Dropout rate: {config.model.dropout_rate}")
    print(f"  📈 Learning rate: {config.model.learning_rate}")
    print(f"  🔄 Data augmentation: {'Enabled' if config.model.enable_augmentation else 'Disabled'}")
    print(f"  🖥️ GPU enabled: {config.inference.enable_gpu}")


if __name__ == "__main__":
    # Print configuration when run directly
    print_config_summary()
    
    # Save default configuration
    config.save_config("config_default.json")
    print("💾 Default configuration saved to config_default.json")
