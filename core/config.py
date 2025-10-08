import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

class Config:
    def __init__(self, initial_data: Optional[Dict[str, Any]] = None):
        self._data = initial_data or {}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __getattr__(self, key: str) -> Any:
        """Allow dot-access: config.app -> self._data['app']"""
        try:
            value = self._data[key]
            if isinstance(value, dict):
                return Config(value)  # recursive wrap
            return value
        except KeyError:
            raise AttributeError(f"No such config key: {key}")

    def __contains__(self, item: str) -> bool:
        # Allow both direct keys and nested detection if needed
        return item in self._data or hasattr(self, item)

    def set(self, key: str, value: Any):
        """Set a value using dot notation."""
        keys = key.split(".")
        ref = self._data
        for k in keys[:-1]:
            ref = ref.setdefault(k, {})
        ref[keys[-1]] = value

    def get(self, key: str, default: Any = None):
        """Get a value using dot notation."""
        keys = key.split(".")
        ref = self._data
        for k in keys:
            if not isinstance(ref, dict) or k not in ref:
                return default
            ref = ref[k]
        return ref

    def all(self) -> Dict[str, Any]:
        return self._data
        
    def load_config(self, config_path: Optional[str] = None, environment: str = "development"):
        """Load configuration with environment support."""
        if config_path and os.path.exists(config_path) and config_path.endswith('.json'):
            self.config_path = config_path
            self._data = self.from_json_file(config_path)
        elif config_path and os.path.exists(config_path) and config_path.endswith('.yaml'):
            self._data_path = config_path
            self._data = self.from_yaml_file(config_path)
        else:
            # Create default config with environment-specific overrides
            self._data = self._create_default_config()
            self._apply_environment_overrides(environment)

        # self._data.validate()
        return self._data

    @classmethod
    def from_json_file(cls, file_path: str) -> 'Config':
        with open(file_path, 'r') as f:
            config_dict = json.load(f)
        return config_dict

    @classmethod
    def from_yaml_file(cls, file_path: str) -> 'Config':
        with open(file_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return config_dict

    def _apply_environment_overrides(self, environment: str):
        """Apply environment-specific configuration overrides."""
        if environment == "production":
            # Production-specific settings
            self._data.training.epochs = 100
            self._data.training.batch_size = 128
            self._data.model.learning_rate = 0.00005
            self._data.production.enable_model_monitoring = True
            self._data.production.enable_backup = True
            self._data.logging.level = "WARNING"
        elif environment == "development":
            # Development-specific settings
            self._data.training.epochs = 20
            self._data.training.batch_size = 32
            self._data.model.learning_rate = 0.001
            self._data.logging.level = "DEBUG"
        elif environment == "testing":
            # Testing-specific settings
            self._data.training.epochs = 5
            self._data.training.batch_size = 16
            self._data.model.learning_rate = 0.01
            self._data.logging.level = "ERROR"

    def save_config(self, file_path: Optional[str] = None):
        """Save current configuration to file."""
        if not self._data:
            raise ValueError("No configuration loaded")

        save_path = file_path or self.config_path or "config.json"
        self._data.save(save_path)

    def copy(self):
        return Config(self._data.copy())