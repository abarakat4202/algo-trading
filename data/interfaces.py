"""
Data pipeline interfaces following SOLID principles.
Defines abstract base classes for dependency injection and testability.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, List, Optional
import pandas as pd
import numpy as np


class IDataLoader(ABC):
    """Interface for data loading operations."""
    
    @abstractmethod
    def load(self, source: str) -> pd.DataFrame:
        """
        Load raw data from source.
        
        Args:
            source: Path or connection string to data source
            
        Returns:
            DataFrame with raw data
        """
        pass
    
    @abstractmethod
    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate loaded data structure and content.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if valid, raises exception otherwise
        """
        pass


class IDataPreprocessor(ABC):
    """Interface for data preprocessing operations."""
    
    @abstractmethod
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply comprehensive preprocessing to data.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Preprocessed DataFrame
        """
        pass
    
    @abstractmethod
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean data (handle missing values, outliers).
        
        Args:
            df: DataFrame to clean
            
        Returns:
            Cleaned DataFrame
        """
        pass


class IFeatureEngineer(ABC):
    """Interface for feature engineering operations."""
    
    @abstractmethod
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw data.
        
        Args:
            df: Preprocessed DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        pass
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names created by this engineer.
        
        Returns:
            List of feature names
        """
        pass
    
    @abstractmethod
    def select_features(self, X: np.ndarray, y: np.ndarray, 
                       feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Apply feature selection to reduce dimensionality.
        
        Args:
            X: Feature matrix
            y: Target values
            feature_names: Names of features
            
        Returns:
            Tuple of (selected features, selected feature names)
        """
        pass


class ITargetCreator(ABC):
    """Interface for target creation operations."""
    
    @abstractmethod
    def create_targets(self, df: pd.DataFrame, 
                      feature_columns: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create prediction targets from data.
        
        Args:
            df: DataFrame with features
            feature_columns: List of feature column names
            
        Returns:
            Tuple of (X, y_direction, y_ohlc, y_volatility)
        """
        pass


class IDataNormalizer(ABC):
    """Interface for data normalization operations."""
    
    @abstractmethod
    def fit(self, X: np.ndarray) -> 'IDataNormalizer':
        """
        Fit normalizer on training data.
        
        Args:
            X: Training data
            
        Returns:
            Self for chaining
        """
        pass
    
    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted normalizer.
        
        Args:
            X: Data to transform
            
        Returns:
            Normalized data
        """
        pass
    
    @abstractmethod
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            X: Data to fit and transform
            
        Returns:
            Normalized data
        """
        pass
    
    @abstractmethod
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Reverse transformation.
        
        Args:
            X: Normalized data
            
        Returns:
            Original scale data
        """
        pass


class IDataPipelineOrchestrator(ABC):
    """Interface for data pipeline orchestration."""
    
    pass

