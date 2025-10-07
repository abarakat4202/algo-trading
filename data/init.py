"""
Consolidated data pipeline module with integrated feature engineering.
This module provides a unified interface for data loading, preprocessing, 
feature engineering, and target creation.
"""
import warnings

# Interfaces (SOLID principle - depend on abstractions)
from .interfaces import (
    IDataLoader,
    IDataPreprocessor,
    IFeatureEngineer,
    ITargetCreator,
    IDataNormalizer,
    IDataPipelineOrchestrator
)

from .loaders import DataLoader
from .preprocessing import DataPreprocessor
from .features import (
    FeatureEngineer,
    TechnicalIndicatorEngine,
    AdvancedSignalProcessing,
    MarketMicrostructureEngine,
    StatisticalFeatureEngine,
    LiquidityVolumeEngine,
    TimeSessionEngine,
    MarketRegimeEngine,
    MultiTimeframeEngine,
    PolynomialInteractionEngine,
    FeatureSelector,
)

# Import the enhanced data pipeline
from .orchestrator import DataPipelineOrchestrator
from .targets import TargetCreator
from .normalizers import DataNormalizer

warnings.filterwarnings('ignore')


__all__ = [
    # Interfaces (SOLID - Dependency Inversion Principle)
    'IDataLoader',
    'IDataPreprocessor',
    'IFeatureEngineer',
    'ITargetCreator',
    'IDataNormalizer',
    'IDataPipelineOrchestrator',
    
    # Core pipeline components
    'DataLoader',
    'DataPreprocessor', 
    'DataPipelineOrchestrator',
    'DataPipelineOrchestrator',  # DI-based orchestrator
    'TargetCreator',  # Target creation service
    'DataNormalizer',  # Normalization service
    
    # Feature engineering components
    'FeatureEngineer',
    'TechnicalIndicatorEngine',
    'AdvancedSignalProcessing',
    'MarketMicrostructureEngine',
    'StatisticalFeatureEngine',
    'LiquidityVolumeEngine',
    'TimeSessionEngine',
    'MarketRegimeEngine',
    'MultiTimeframeEngine',
    'PolynomialInteractionEngine',
    'FeatureSelector',
]

# Version information
__version__ = '2.0.0'
__author__ = 'Trading System Team'
__description__ = 'Consolidated financial time series data pipeline with advanced feature engineering'