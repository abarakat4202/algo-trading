"""
Model Factory for creating financial forecasting models.

Uses Factory and Registry patterns for flexible model instantiation.
Supports dependency injection and configuration-driven model selection.
"""
import logging
from typing import Dict, Any, Type, Optional, List
import torch

from .interfaces import IFinancialModel


class ModelFactory:
    """
    Factory for creating financial forecasting models.
    
    Follows the Factory pattern:
    - Centralized model creation
    - Easy to add new models (just register)
    - Config-driven model selection
    - Supports dependency injection
    
    Usage:
        # Register models
        ModelFactory.register('tft', TemporalFusionTransformer)
        
        # Create model
        model = ModelFactory.create(
            model_type='tft',
            config=config['models']['tft'],
            input_size=100,
            forecast_horizon=4
        )
    """
    
    _models: Dict[str, Type[IFinancialModel]] = {}
    _logger = logging.getLogger(__name__)
    
    @classmethod
    def register(cls, name: str, model_class: Type[IFinancialModel]) -> None:
        """
        Register a model class.
        
        Args:
            name: Model identifier (e.g., 'tft', 'hlstm')
            model_class: Model class (must implement IFinancialModel)
        """
        if not issubclass(model_class, IFinancialModel):
            raise TypeError(f"{model_class.__name__} must implement IFinancialModel")
        
        cls._models[name] = model_class
        cls._logger.debug(f"Registered model: {name} -> {model_class.__name__}")
    
    @classmethod
    def unregister(cls, name: str) -> None:
        """Unregister a model (useful for testing)."""
        if name in cls._models:
            del cls._models[name]
            cls._logger.debug(f"Unregistered model: {name}")
    
    @classmethod
    def create(
        cls,
        model_type: str,
        config: Dict[str, Any],
        input_size: int,
        forecast_horizon: int,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> IFinancialModel:
        """
        Create a model instance.
        
        Args:
            model_type: Type of model (must be registered)
            config: Model configuration dictionary
            input_size: Number of input features
            forecast_horizon: Number of steps to forecast
            device: Device to place model on
            **kwargs: Additional model-specific parameters
            
        Returns:
            Initialized model instance
            
        Raises:
            ValueError: If model_type is not registered
        """
        if model_type not in cls._models:
            available = ', '.join(cls._models.keys())
            raise ValueError(
                f"Unknown model type: '{model_type}'. "
                f"Available models: {available}"
            )
        
        model_class = cls._models[model_type]
        
        # Create model with standard parameters
        try:
            model = model_class(
                config=config,
                input_size=input_size,
                forecast_horizon=forecast_horizon,
                **kwargs
            )
        except TypeError as e:
            # Fallback: try without config if constructor doesn't accept it
            cls._logger.warning(
                f"Model {model_class.__name__} doesn't accept config parameter, "
                f"trying without: {e}"
            )
            model = model_class(
                input_size=input_size,
                forecast_horizon=forecast_horizon,
                **kwargs
            )
        
        # Move to device if specified
        if device is not None:
            model = model.to(device)
        
        cls._logger.info(
            f"Created {model_type} model: {model.get_num_parameters():,} parameters"
        )
        
        return model
    
    @classmethod
    def create_from_config(
        cls,
        config: Dict[str, Any],
        input_size: int,
        forecast_horizon: int,
        model_name: Optional[str] = None
    ) -> IFinancialModel:
        """
        Create model from full config (convenience method).
        
        Args:
            config: Full system config
            input_size: Number of input features
            forecast_horizon: Forecast horizon
            model_name: Specific model to create (if None, uses config['model_type'])
            
        Returns:
            Created model
        """
        # Determine model type
        if model_name is None:
            model_name = config.get('model_type', 'tft')
        
        # Get model-specific config
        model_config = config.get('models', {}).get(model_name, {})
        
        # Get device
        device_str = config.get('training', {}).get('device', 'auto')
        if device_str == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(device_str)
        
        return cls.create(
            model_type=model_name,
            config=model_config,
            input_size=input_size,
            forecast_horizon=forecast_horizon,
            device=device
        )
    
    @classmethod
    def list_models(cls) -> List[str]:
        """Get list of registered model names."""
        return list(cls._models.keys())
    
    @classmethod
    def get_model_class(cls, name: str) -> Type[IFinancialModel]:
        """
        Get model class by name.
        
        Args:
            name: Model name
            
        Returns:
            Model class
        """
        if name not in cls._models:
            raise ValueError(f"Unknown model: {name}")
        return cls._models[name]
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if a model is registered."""
        return name in cls._models


class EnsembleFactory:
    """
    Factory for creating ensemble models.
    
    Supports creating ensembles from multiple model types.
    """
    
    _logger = logging.getLogger(__name__)
    
    @classmethod
    def create_ensemble(
        cls,
        model_configs: List[Dict[str, Any]],
        input_size: int,
        forecast_horizon: int,
        device: Optional[torch.device] = None
    ) -> List[IFinancialModel]:
        """
        Create an ensemble of models.
        
        Args:
            model_configs: List of model configurations
                Each config should have 'type' and 'config' keys
            input_size: Number of input features
            forecast_horizon: Forecast horizon
            device: Device for models
            
        Returns:
            List of initialized models
        """
        models = []
        
        for i, model_cfg in enumerate(model_configs):
            model_type = model_cfg.get('type')
            model_config = model_cfg.get('config', {})
            
            try:
                model = ModelFactory.create(
                    model_type=model_type,
                    config=model_config,
                    input_size=input_size,
                    forecast_horizon=forecast_horizon,
                    device=device
                )
                models.append(model)
                cls._logger.info(f"Created ensemble model {i+1}/{len(model_configs)}: {model_type}")
            except Exception as e:
                cls._logger.error(f"Failed to create model {i+1} ({model_type}): {e}")
                raise
        
        return models
    
    @classmethod
    def create_from_config(
        cls,
        config: Dict[str, Any],
        input_size: int,
        forecast_horizon: int
    ) -> List[IFinancialModel]:
        """
        Create ensemble from config.
        
        Args:
            config: System config with 'ensemble' section
            input_size: Number of input features
            forecast_horizon: Forecast horizon
            
        Returns:
            List of ensemble models
        """
        ensemble_config = config.get('ensemble', {})
        model_configs = ensemble_config.get('models', [])
        
        # Get device
        device_str = config.get('training', {}).get('device', 'auto')
        if device_str == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(device_str)
        
        return cls.create_ensemble(
            model_configs=model_configs,
            input_size=input_size,
            forecast_horizon=forecast_horizon,
            device=device
        )
