"""
Centralized Normalization Manager for all models and workflows.

Provides:
- Unified normalization across train/predict/backtest/analyze
- Serializable normalization state with versioning
- Config-driven scaler selection
- Automatic state persistence and loading
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np
import joblib
from datetime import datetime

from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler


class NormalizationManager:
    """
    Centralized normalization manager with state persistence.
    
    Features:
    - Config-driven scaler selection
    - Automatic state save/load
    - Versioning for reproducibility
    - Integration with all workflows
    """
    
    VERSION = "1.0.0"
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize normalization manager.
        
        Args:
            config: System configuration
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Get normalization config
        norm_config = config.get('normalization', config.get('features', {}))
        
        # Scaler configuration
        self.scaler_type = norm_config.get('scaler_type', 'RobustScaler')
        self.scaler = self._create_scaler(self.scaler_type)
        
        # State tracking
        self._is_fitted = False
        self._fit_timestamp = None
        self._fit_data_shape = None
        self._feature_names = None
        
        # Versioning
        self.state_version = self.VERSION
        self.config_hash = self._compute_config_hash()
        
        self.logger.info(f"Initialized NormalizationManager (scaler={self.scaler_type}, version={self.VERSION})")
    
    def _create_scaler(self, scaler_type: str):
        """Create scaler instance from type string."""
        scaler_map = {
            'RobustScaler': RobustScaler,
            'StandardScaler': StandardScaler,
            'MinMaxScaler': MinMaxScaler
        }
        
        if scaler_type not in scaler_map:
            self.logger.warning(f"Unknown scaler type '{scaler_type}', defaulting to RobustScaler")
            scaler_type = 'RobustScaler'
        
        return scaler_map[scaler_type]()
    
    def _compute_config_hash(self) -> str:
        """Compute hash of normalization config for versioning."""
        import hashlib
        
        norm_config = self.config.get('normalization', self.config.get('features', {}))
        config_str = json.dumps(norm_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def fit(self, X: np.ndarray, feature_names: Optional[list] = None) -> 'NormalizationManager':
        """
        Fit scaler on training data.
        
        Args:
            X: Training data (2D or 3D array)
            feature_names: Optional feature names for tracking
            
        Returns:
            Self for chaining
        """
        # Handle 3D input (batch, sequence, features)
        original_shape = X.shape
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_2d = X.reshape(-1, n_features)
        else:
            X_2d = X
            n_features = X.shape[1] if X.ndim == 2 else 1
        
        self.logger.info(f"Fitting {self.scaler_type} on {X_2d.shape[0]} samples, {n_features} features")
        
        # Fit scaler
        self.scaler.fit(X_2d)
        
        # Update state
        self._is_fitted = True
        self._fit_timestamp = datetime.now().isoformat()
        self._fit_data_shape = original_shape
        self._feature_names = feature_names
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted scaler.
        
        Args:
            X: Data to transform
            
        Returns:
            Normalized data with same shape as input
        """
        if not self._is_fitted:
            raise RuntimeError("Scaler must be fitted before transform. Call fit() first.")
        
        original_shape = X.shape
        
        # Handle 3D input
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_2d = X.reshape(-1, n_features)
        else:
            X_2d = X
        
        # Transform
        X_normalized = self.scaler.transform(X_2d)
        
        # Reshape to original shape
        X_normalized = X_normalized.reshape(original_shape).astype(np.float32)
        
        return X_normalized
    
    def fit_transform(self, X: np.ndarray, feature_names: Optional[list] = None) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, feature_names).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            X: Normalized data
            
        Returns:
            Data in original scale
        """
        if not self._is_fitted:
            raise RuntimeError("Scaler must be fitted before inverse_transform")
        
        original_shape = X.shape
        
        # Handle 3D input
        if X.ndim == 3:
            n_samples, seq_len, n_features = X.shape
            X_2d = X.reshape(-1, n_features)
        else:
            X_2d = X
        
        # Inverse transform
        X_original = self.scaler.inverse_transform(X_2d)
        
        # Reshape
        X_original = X_original.reshape(original_shape).astype(np.float32)
        
        return X_original
    
    def save_state(self, path: str) -> None:
        """
        Save normalization state to disk.
        
        Args:
            path: Save path (.pkl file)
        """
        if not self._is_fitted:
            self.logger.warning("Saving unfitted scaler state")
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'scaler': self.scaler,
            'scaler_type': self.scaler_type,
            'is_fitted': self._is_fitted,
            'fit_timestamp': self._fit_timestamp,
            'fit_data_shape': self._fit_data_shape,
            'feature_names': self._feature_names,
            'version': self.state_version,
            'config_hash': self.config_hash
        }
        
        joblib.dump(state, path)
        self.logger.info(f"Saved normalization state to {path}")
    
    def load_state(self, path: str) -> None:
        """
        Load normalization state from disk.
        
        Args:
            path: Load path (.pkl file)
        """
        state = joblib.load(path)
        
        # Verify version compatibility
        if state.get('version') != self.VERSION:
            self.logger.warning(
                f"Version mismatch: saved={state.get('version')}, current={self.VERSION}"
            )
        
        # Verify config compatibility
        if state.get('config_hash') != self.config_hash:
            self.logger.warning(
                f"Config hash mismatch: saved={state.get('config_hash')}, current={self.config_hash}"
            )
        
        # Load state
        self.scaler = state['scaler']
        self.scaler_type = state['scaler_type']
        self._is_fitted = state['is_fitted']
        self._fit_timestamp = state.get('fit_timestamp')
        self._fit_data_shape = state.get('fit_data_shape')
        self._feature_names = state.get('feature_names')
        
        self.logger.info(f"Loaded normalization state from {path}")
        self.logger.info(f"  Scaler: {self.scaler_type}, Fitted: {self._is_fitted}")
        if self._fit_timestamp:
            self.logger.info(f"  Fit timestamp: {self._fit_timestamp}")
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get normalization state information."""
        return {
            'scaler_type': self.scaler_type,
            'is_fitted': self._is_fitted,
            'fit_timestamp': self._fit_timestamp,
            'fit_data_shape': self._fit_data_shape,
            'num_features': self._fit_data_shape[-1] if self._fit_data_shape else None,
            'feature_names': self._feature_names,
            'version': self.state_version,
            'config_hash': self.config_hash
        }
    
    def normalize_splits(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        feature_names: Optional[list] = None
    ) -> Tuple[np.ndarray, ...]:
        """
        Normalize train/val/test splits (fits on train only).
        
        Args:
            X_train: Training data
            X_val: Validation data (optional)
            X_test: Test data (optional)
            feature_names: Feature names (optional)
            
        Returns:
            Tuple of normalized (X_train, X_val, X_test) or subset
        """
        # Fit on training data
        self.fit(X_train, feature_names)
        
        # Transform all splits
        results = [self.transform(X_train)]
        
        if X_val is not None:
            results.append(self.transform(X_val))
        
        if X_test is not None:
            results.append(self.transform(X_test))
        
        return tuple(results)
    
    @property
    def is_fitted(self) -> bool:
        """Check if scaler is fitted."""
        return self._is_fitted
    
    def __repr__(self) -> str:
        """String representation."""
        status = "fitted" if self._is_fitted else "unfitted"
        return f"NormalizationManager(scaler={self.scaler_type}, {status}, v{self.VERSION})"
