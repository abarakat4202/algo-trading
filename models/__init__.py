"""
Models package for financial time series prediction.

Includes:
- Model interfaces (IFinancialModel, IModelTrainer, etc.)
- Model factory for dependency injection
- Concrete model implementations
"""
# Interfaces (SOLID - Dependency Inversion Principle)
from .interfaces import (
    IFinancialModel,
    IEnsembleStrategy,
    IModelTrainer,
    ILossFunction
)

# Base model implementation
from .base_model import BaseFinancialModel

# Factory pattern for model creation
from .factory import ModelFactory, EnsembleFactory
from .registry import register_all_models, get_available_models

# Legacy imports (backward compatibility)
from .architectures import create_model, LSTMModel, TransformerModel, ChronosModel
from .advanced_training import MultiTaskLoss
from trading.signals import SignalGenerator

__all__ = [
    # Interfaces
    'IFinancialModel',
    'IEnsembleStrategy',
    'IModelTrainer',
    'ILossFunction',
    
    # Base implementation
    'BaseFinancialModel',
    
    # Factories
    'ModelFactory',
    'EnsembleFactory',
    
    # Registry
    'register_all_models',
    'get_available_models',
    
    # Legacy models
    'create_model',
    'LSTMModel',
    'TransformerModel',
    'ChronosModel',
    'MultiTaskLoss',
    'SignalGenerator'
]

__version__ = '3.0.0'
__description__ = 'Financial forecasting models with interface-based design and dependency injection'
