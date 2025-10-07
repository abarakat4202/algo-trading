"""
Configuration helper utilities for type-safe config access.
Eliminates hardcoded defaults and provides validation.
"""
from typing import Any, Optional, Union, List
import logging

logger = logging.getLogger(__name__)


def get_config_value(
    config: dict,
    path: str,
    default: Any = None,
    required: bool = False,
    value_type: Optional[type] = None
) -> Any:
    """
    Get configuration value using dot notation with validation.
    
    Args:
        config: Configuration dictionary
        path: Dot-separated path (e.g., 'models.transformer.d_model')
        default: Default value if path not found (only used if not required)
        required: If True, raises ValueError when path not found
        value_type: Expected type for validation (int, float, str, list, dict)
    
    Returns:
        Configuration value
    
    Raises:
        ValueError: If required=True and path not found
        TypeError: If value doesn't match expected type
    
    Examples:
        >>> config = {'models': {'transformer': {'d_model': 256}}}
        >>> get_config_value(config, 'models.transformer.d_model')
        256
        >>> get_config_value(config, 'models.lstm.hidden_size', default=128)
        128
        >>> get_config_value(config, 'training.epochs', required=True)
        ValueError: Required config 'training.epochs' not found
    """
    keys = path.split('.')
    value = config
    
    try:
        for key in keys:
            value = value[key]
        
        # Type validation if specified
        if value_type is not None and value is not None:
            if not isinstance(value, value_type):
                raise TypeError(
                    f"Config '{path}' has type {type(value).__name__}, "
                    f"expected {value_type.__name__}"
                )
        
        return value
        
    except (KeyError, TypeError) as e:
        if required:
            raise ValueError(
                f"Required configuration '{path}' not found in config. "
                f"Please add it to config.yaml"
            ) from e
        
        logger.debug(f"Config '{path}' not found, using default: {default}")
        return default


def validate_config_section(
    config: dict,
    section: str,
    required_keys: List[str],
    optional_keys: Optional[List[str]] = None
) -> bool:
    """
    Validate that a config section has all required keys.
    
    Args:
        config: Configuration dictionary
        section: Section name (dot notation supported)
        required_keys: List of required key names
        optional_keys: List of optional key names (for logging)
    
    Returns:
        True if valid
    
    Raises:
        ValueError: If any required keys are missing
    
    Example:
        >>> validate_config_section(
        ...     config, 
        ...     'models.transformer',
        ...     ['d_model', 'nhead', 'num_layers']
        ... )
    """
    section_config = get_config_value(config, section, required=True)
    
    missing_keys = []
    for key in required_keys:
        if key not in section_config:
            missing_keys.append(key)
    
    if missing_keys:
        raise ValueError(
            f"Config section '{section}' is missing required keys: {missing_keys}. "
            f"Please add them to config.yaml"
        )
    
    # Log info about optional keys
    if optional_keys:
        present_optional = [k for k in optional_keys if k in section_config]
        missing_optional = [k for k in optional_keys if k not in section_config]
        if missing_optional:
            logger.info(
                f"Config '{section}': Using defaults for optional keys: {missing_optional}"
            )
    
    return True


def get_model_config(config: dict, model_name: str) -> dict:
    """
    Get model-specific configuration with validation.
    
    Args:
        config: Full configuration dictionary
        model_name: Name of the model
    
    Returns:
        Model configuration dictionary
    
    Raises:
        ValueError: If model config not found
    """
    model_config = get_config_value(
        config,
        f'models.{model_name}',
        required=True
    )
    
    # Validate common required keys
    required_keys = ['batch_size', 'learning_rate', 'epochs']
    for key in required_keys:
        if key not in model_config:
            logger.warning(
                f"Model '{model_name}' missing '{key}', "
                f"may use system default"
            )
    
    return model_config


def get_training_config(config: dict) -> dict:
    """Get training configuration with validation."""
    return get_config_value(config, 'training', required=True)


def get_data_config(config: dict) -> dict:
    """Get data configuration with validation."""
    return get_config_value(config, 'data', required=True)


def get_features_config(config: dict) -> dict:
    """Get features configuration with validation."""
    return get_config_value(config, 'features', required=True)


class ConfigValidator:
    """Validate entire configuration structure."""
    
    REQUIRED_SECTIONS = ['data', 'features', 'models', 'training', 'logging']
    
    @staticmethod
    def validate(config: dict) -> bool:
        """
        Validate complete configuration structure.
        
        Args:
            config: Configuration dictionary to validate
        
        Returns:
            True if valid
        
        Raises:
            ValueError: If validation fails
        """
        # Check required top-level sections
        missing_sections = [
            section for section in ConfigValidator.REQUIRED_SECTIONS
            if section not in config
        ]
        
        if missing_sections:
            raise ValueError(
                f"Configuration missing required sections: {missing_sections}"
            )
        
        # Validate data section
        validate_config_section(
            config, 'data',
            required_keys=['sequence_length', 'forecast_horizon', 'train_split']
        )
        
        # Validate features section
        validate_config_section(
            config, 'features',
            required_keys=['scaler_type']
        )
        
        # Validate training section
        validate_config_section(
            config, 'training',
            required_keys=['optimizer', 'loss_weights']
        )
        
        logger.info("✅ Configuration validation passed")
        return True


# Convenience functions for common config patterns
def get_with_fallback(config: dict, primary_path: str, fallback_path: str, default: Any = None) -> Any:
    """Try primary path, then fallback, then default."""
    value = get_config_value(config, primary_path, default=None)
    if value is not None:
        return value
    
    value = get_config_value(config, fallback_path, default=None)
    if value is not None:
        return value
    
    return default


def merge_configs(base: dict, override: dict) -> dict:
    """Deep merge two config dictionaries."""
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result
