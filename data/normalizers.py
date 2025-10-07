"""
Data normalization for time-series features.

Handles feature scaling with configurable scalers (RobustScaler, StandardScaler, MinMaxScaler).
"""
import numpy as np
from typing import Tuple, Dict, Any
import logging
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from .interfaces import IDataNormalizer
from utils.logging import setup_logging


class DataNormalizer(IDataNormalizer):
    """
    Normalizes features using configurable sklearn scalers.
    
    Responsibilities:
    - Fit scaler on training data
    - Transform train/val/test datasets
    - Handle 3D time-series data (samples, sequence_length, features)
    - Support multiple scaler types (RobustScaler, StandardScaler, MinMaxScaler)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize normalizer.
        
        Args:
            config: System configuration
        """
        self.config = config
        self.logger = setup_logging(config['logging'], self.__class__.__name__)
        self.scaler = self._get_scaler(config)
        self._is_fitted = False
    
    def _get_scaler(self, config: Dict[str, Any]):
        """Get the scaler based on configuration."""
        scaler_type = config['features'].get('scaler_type', 'RobustScaler')
        scaler_map = {
            'RobustScaler': RobustScaler,
            'StandardScaler': StandardScaler,
            'MinMaxScaler': MinMaxScaler
        }
        
        if scaler_type not in scaler_map:
            self.logger.warning(f"Unknown scaler type '{scaler_type}', defaulting to RobustScaler")
            scaler_type = 'RobustScaler'
        
        return scaler_map[scaler_type]()
    
    def fit(self, X: np.ndarray) -> 'IDataNormalizer':
        """
        Fit normalizer on training data.
        
        Args:
            X: Training data (3D: samples, sequence_length, features)
            
        Returns:
            Self for chaining
        """
        if len(X) == 0:
            self.logger.warning("Empty training set provided, skipping fit")
            return self
        
        # Reshape 3D to 2D for scaler fitting
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_reshaped = X.reshape(-1, n_features)
        else:
            X_reshaped = X
        
        self.logger.info(f"Fitting {type(self.scaler).__name__} on training data...")
        self.scaler.fit(X_reshaped)
        self._is_fitted = True
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted normalizer.
        
        Args:
            X: Data to transform (3D: samples, sequence_length, features)
            
        Returns:
            Normalized data with same shape as input
        """
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform. Call fit() first.")
        
        if len(X) == 0:
            self.logger.warning("Empty dataset provided, returning unchanged")
            return X
        
        original_shape = X.shape
        
        # Reshape 3D to 2D for transformation
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_reshaped = X.reshape(-1, n_features)
        else:
            X_reshaped = X
        
        # Transform
        X_normalized = self.scaler.transform(X_reshaped)
        
        # Reshape back to original shape
        X_normalized = X_normalized.reshape(original_shape).astype(np.float32)
        
        return X_normalized
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit normalizer and transform in one step.
        
        Args:
            X: Training data
            
        Returns:
            Normalized data
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            X: Normalized data
            
        Returns:
            Data in original scale
        """
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform. Call fit() first.")
        
        if len(X) == 0:
            return X
        
        original_shape = X.shape
        
        # Reshape 3D to 2D for transformation
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_reshaped = X.reshape(-1, n_features)
        else:
            X_reshaped = X
        
        # Inverse transform
        X_original = self.scaler.inverse_transform(X_reshaped)
        
        # Reshape back to original shape
        X_original = X_original.reshape(original_shape).astype(np.float32)
        
        return X_original
    
    def normalize_splits(self, X_train: np.ndarray, X_val: np.ndarray, 
                        X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalize train/val/test splits.
        
        Fits on training data only, then transforms all splits.
        
        Args:
            X_train: Training features
            X_val: Validation features
            X_test: Test features
            
        Returns:
            Tuple of normalized (X_train, X_val, X_test)
        """
        self.logger.info(f"Using {type(self.scaler).__name__} for feature normalization")
        
        # Fit on training data
        self.fit(X_train)
        
        # Transform all datasets
        normalized_datasets = []
        for name, X in [('train', X_train), ('val', X_val), ('test', X_test)]:
            if len(X) == 0:
                self.logger.info(f"Skipping empty {name} set")
                normalized_datasets.append(X)
                continue
            
            self.logger.info(f"Normalizing {name} set (shape: {X.shape})...")
            X_normalized = self.transform(X)
            normalized_datasets.append(X_normalized)
        
        self.logger.info("Feature normalization completed successfully")
        return tuple(normalized_datasets)
    
    def get_scaler_params(self) -> Dict[str, Any]:
        """
        Get scaler parameters (for saving/logging).
        
        Returns:
            Dictionary of scaler parameters
        """
        if not self._is_fitted:
            return {'fitted': False, 'scaler_type': type(self.scaler).__name__}
        
        params = {
            'fitted': True,
            'scaler_type': type(self.scaler).__name__
        }
        
        # Add scaler-specific parameters
        if hasattr(self.scaler, 'center_'):
            params['center'] = self.scaler.center_.tolist() if hasattr(self.scaler.center_, 'tolist') else None
        if hasattr(self.scaler, 'scale_'):
            params['scale'] = self.scaler.scale_.tolist() if hasattr(self.scaler.scale_, 'tolist') else None
        if hasattr(self.scaler, 'mean_'):
            params['mean'] = self.scaler.mean_.tolist() if hasattr(self.scaler.mean_, 'tolist') else None
        if hasattr(self.scaler, 'var_'):
            params['var'] = self.scaler.var_.tolist() if hasattr(self.scaler.var_, 'tolist') else None
        
        return params
