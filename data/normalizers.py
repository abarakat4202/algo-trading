"""
Data normalization for time-series features.

Handles feature scaling with configurable scalers (RobustScaler, StandardScaler, MinMaxScaler).
"""
import numpy as np
from typing import Tuple, Dict, Any
from core import _app
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from .interfaces import IDataNormalizer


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
        app = _app()
        self.logger = app.make("logger", name=__name__)
        self.scaler = self._get_scaler(config)
        self._is_fitted = False
    
    def _get_scaler(self, config: Dict[str, Any]):
        """Get the scaler based on configuration, including optional parameters."""
        features_cfg = config.get('features', {})
        scaler_type = features_cfg.get('scaler_type', 'RobustScaler')
        scaler_map = {
            'RobustScaler': RobustScaler,
            'StandardScaler': StandardScaler,
            'MinMaxScaler': MinMaxScaler
        }
        
        if scaler_type not in scaler_map:
            self.logger.warning(f"Unknown scaler type '{scaler_type}', defaulting to RobustScaler")
            scaler_type = 'RobustScaler'
        
        # Optional per-scaler parameters (filtered to avoid unexpected kwargs)
        raw_params = features_cfg.get('scaler_params', {}) or {}
        allowed_params = {
            'StandardScaler': {'with_mean', 'with_std', 'copy'},
            'RobustScaler': {'with_centering', 'with_scaling', 'quantile_range', 'unit_variance', 'copy'},
            'MinMaxScaler': {'feature_range', 'copy', 'clip'},
        }.get(scaler_type, set())
        params = {k: v for k, v in raw_params.items() if k in allowed_params}
        
        # Normalize tuple-like parameters if provided as lists
        if 'quantile_range' in params and isinstance(params['quantile_range'], (list, tuple)):
            params['quantile_range'] = tuple(params['quantile_range'])
        if 'feature_range' in params and isinstance(params['feature_range'], (list, tuple)):
            params['feature_range'] = tuple(params['feature_range'])
        
        scaler_cls = scaler_map[scaler_type]
        try:
            scaler = scaler_cls(**params)
        except TypeError as e:
            self.logger.warning(f"Failed to initialize {scaler_type} with params {params}: {e}. Falling back to defaults.")
            scaler = scaler_cls()
        
        self.logger.info(f"Initialized scaler {scaler_type} with params: {getattr(scaler, 'get_params', lambda: {})()}")
        return scaler
    
    def fit(self, X: np.ndarray) -> 'IDataNormalizer':
        """
        Fit normalizer on training data using memory-efficient batch processing.
        
        Args:
            X: Training data (3D: samples, sequence_length, features)
            
        Returns:
            Self for chaining
        """
        if len(X) == 0:
            self.logger.warning("Empty training set provided, skipping fit")
            return self
        
        self.logger.info(f"Fitting {type(self.scaler).__name__} on training data...")
        
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            self.logger.info(f"Processing 3D data: {n_samples} samples × {seq_len} timesteps × {n_features} features")
            
            # Memory-efficient approach: use partial_fit if available, otherwise sample
            if hasattr(self.scaler, 'partial_fit'):
                # Use partial_fit for incremental learning
                batch_size = min(10000, n_samples)
                for i in range(0, n_samples, batch_size):
                    end_idx = min(i + batch_size, n_samples)
                    batch = X[i:end_idx].reshape(-1, n_features)
                    self.scaler.partial_fit(batch)
            else:
                # For StandardScaler: use statistical approach or sampling
                if n_samples * seq_len > 50_000_000:  # > 50M data points
                    self.logger.warning(f"Large dataset detected ({n_samples * seq_len:,} points). Using sampling approach.")
                    # Sample 10% of data for fitting to avoid OOM
                    sample_size = max(10000, n_samples // 10)
                    indices = np.random.choice(n_samples, size=sample_size, replace=False)
                    X_sample = X[indices].reshape(-1, n_features)
                    self.scaler.fit(X_sample)
                    self.logger.info(f"Fitted on {len(X_sample):,} sampled data points")
                else:
                    # Small enough to fit in memory
                    X_reshaped = X.reshape(-1, n_features)
                    self.scaler.fit(X_reshaped)
        else:
            # 2D data - fit directly
            self.scaler.fit(X)
        
        self._is_fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted normalizer with memory-efficient batch processing.
        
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
        
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            
            # Check if we need batch processing to avoid OOM
            if n_samples * seq_len > 50_000_000:  # > 50M data points
                self.logger.info(f"Large dataset detected. Using batch processing for transformation.")
                
                # Process in batches to avoid memory issues
                batch_size = min(5000, n_samples)  # Smaller batches for transform
                X_normalized = np.empty(original_shape, dtype=np.float32)
                
                for i in range(0, n_samples, batch_size):
                    end_idx = min(i + batch_size, n_samples)
                    batch = X[i:end_idx]
                    batch_reshaped = batch.reshape(-1, n_features)
                    batch_normalized = self.scaler.transform(batch_reshaped)
                    X_normalized[i:end_idx] = batch_normalized.reshape(batch.shape).astype(np.float32)
                    
                    if i % (batch_size * 10) == 0:  # Log progress every 10 batches
                        progress = (end_idx / n_samples) * 100
                        self.logger.info(f"Transformation progress: {progress:.1f}%")
                
                return X_normalized
            else:
                # Small enough to process at once
                X_reshaped = X.reshape(-1, n_features)
                X_normalized = self.scaler.transform(X_reshaped)
                return X_normalized.reshape(original_shape).astype(np.float32)
        else:
            # 2D data - transform directly
            X_normalized = self.scaler.transform(X)
            return X_normalized.astype(np.float32)
    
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
        Inverse transform normalized data back to original scale with memory-efficient processing.
        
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
        
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            
            # Check if we need batch processing to avoid OOM
            if n_samples * seq_len > 50_000_000:  # > 50M data points
                self.logger.info(f"Large dataset detected. Using batch processing for inverse transformation.")
                
                # Process in batches to avoid memory issues
                batch_size = min(5000, n_samples)
                X_original = np.empty(original_shape, dtype=np.float32)
                
                for i in range(0, n_samples, batch_size):
                    end_idx = min(i + batch_size, n_samples)
                    batch = X[i:end_idx]
                    batch_reshaped = batch.reshape(-1, n_features)
                    batch_original = self.scaler.inverse_transform(batch_reshaped)
                    X_original[i:end_idx] = batch_original.reshape(batch.shape).astype(np.float32)
                
                return X_original
            else:
                # Small enough to process at once
                X_reshaped = X.reshape(-1, n_features)
                X_original = self.scaler.inverse_transform(X_reshaped)
                return X_original.reshape(original_shape).astype(np.float32)
        else:
            # 2D data - inverse transform directly
            X_original = self.scaler.inverse_transform(X)
            return X_original.astype(np.float32)
    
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
            'scaler_type': type(self.scaler).__name__,
            'init_params': getattr(self.scaler, 'get_params', lambda: {})()
        }
        
        # Add scaler-specific learned statistics
        if hasattr(self.scaler, 'center_'):
            params['center'] = self.scaler.center_.tolist() if hasattr(self.scaler.center_, 'tolist') else None
        if hasattr(self.scaler, 'scale_'):
            params['scale'] = self.scaler.scale_.tolist() if hasattr(self.scaler.scale_, 'tolist') else None
        if hasattr(self.scaler, 'mean_'):
            params['mean'] = self.scaler.mean_.tolist() if hasattr(self.scaler.mean_, 'tolist') else None
        if hasattr(self.scaler, 'var_'):
            params['var'] = self.scaler.var_.tolist() if hasattr(self.scaler.var_, 'tolist') else None
        
        return params
