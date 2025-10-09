"""
Target creation for time-series forecasting.

Creates direction, OHLC, and volatility targets with configurable classification schemes.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List
from core import _app

from .interfaces import ITargetCreator
from utils.target_utils import (
    classify_direction, get_num_classes_for_scheme, 
    calculate_class_weights, log_class_distribution,
    validate_targets_and_predictions
)


class TargetCreator(ITargetCreator):
    """
    Creates prediction targets for financial time-series forecasting.
    
    Responsibilities:
    - Direction classification (binary/ternary/multi-class)
    - OHLC target calculation
    - Volatility estimation using multiple estimators
    - Sequence creation for time-series models
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize target creator.
        
        Args:
            config: System configuration
        """
        self.config = config
        app = _app()
        self.logger = app.make("logger", name=__name__)
    
    def create_targets(self, df: pd.DataFrame, 
                      feature_columns: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create prediction targets from engineered features.
        
        Args:
            df: DataFrame with engineered features
            feature_columns: List of feature column names to use
            
        Returns:
            Tuple of (X, y_direction, y_ohlc, y_volatility)
        """
        sequence_length = self.config['data'].get('sequence_length', 96)
        horizon = self.config['data'].get('forecast_horizon', 4)
        
        if sequence_length <= 0 or horizon <= 0:
            raise ValueError("sequence_length and forecast_horizon must be positive")
        
        # Extract feature data
        feature_data = df[feature_columns].values.astype(np.float32)
        
        # Prepare target data
        close_data = df['close'].values.astype(np.float32)
        ohlc_data = df[['open', 'high', 'low', 'close']].values.astype(np.float32)
        
        # Calculate volatility targets
        realized_vol = self._calculate_enhanced_volatility(df, horizon)
        
        # Calculate sample dimensions
        n_total = len(df)
        n_samples = n_total - sequence_length - horizon + 1
        
        if n_samples <= 0:
            raise ValueError(f"Insufficient data: need {sequence_length + horizon} rows, have {n_total}")
        
        self.logger.info(f"Creating {n_samples:,} samples with {len(feature_columns)} features")
        
        # Preallocate arrays
        X = np.empty((n_samples, sequence_length, len(feature_columns)), dtype=np.float32)
        y_direction = np.empty(n_samples, dtype=np.int64)
        y_ohlc = np.empty((n_samples, horizon * 4), dtype=np.float32)
        y_volatility = np.empty((n_samples, horizon), dtype=np.float32)
        
        # Get classification configuration
        direction_scheme = self.config['data'].get('direction_classification', 'multi_class')
        threshold = self.config['data'].get('direction_threshold', 0.002)
        strong_threshold = self.config['data'].get('strong_direction_threshold', threshold)
        weak_threshold = self.config['data'].get('weak_direction_threshold', threshold * 0.5)
        
        # Create samples
        for i in range(n_samples):
            # Features: sequence window
            X[i] = feature_data[i:i + sequence_length]
            
            # Target indices
            target_start = i + sequence_length
            target_end = target_start + horizon
            current_price = close_data[i + sequence_length - 1]
            
            # Direction classification using centralized logic
            future_close = close_data[target_start + horizon - 1]
            future_return = (future_close - current_price) / current_price
            
            # Check for strict neutral handling
            strict_neutral = self.config.get('labeling', {}).get('strict_neutral', False)
            
            # Handle neutral returns specially if configured
            if direction_scheme == 'multi_class' and strict_neutral:
                # Custom logic for true neutral handling
                if abs(future_return) < weak_threshold * 0.1:  # Very close to zero
                    # Alternate assignment or use specific neutral class
                    y_direction[i] = 1 if i % 2 == 0 else 2  # Alternate for balance
                else:
                    y_direction[i] = classify_direction(
                        future_return, threshold, direction_scheme, 
                        strong_threshold, weak_threshold
                    )
            else:
                # Standard classification
                y_direction[i] = classify_direction(
                    future_return, threshold, direction_scheme, 
                    strong_threshold, weak_threshold
                )
            
            # OHLC targets (percentage changes)
            future_ohlc = ohlc_data[target_start:target_end]
            ohlc_pct_changes = (future_ohlc - current_price) / current_price
            y_ohlc[i] = ohlc_pct_changes.flatten()
            
            # Volatility targets
            y_volatility[i] = realized_vol[target_start:target_end]
        
        # Log class distribution and validate targets
        log_class_distribution(y_direction, direction_scheme, self.logger, "Target Creation - ")
        
        # Validate targets
        expected_classes = get_num_classes_for_scheme(direction_scheme)
        validation = validate_targets_and_predictions(y_direction, y_direction, direction_scheme)
        if not validation['valid']:
            self.logger.warning(f"Target validation issues: {validation['issues']}")
        
        self.logger.info(f"Target creation completed. Shapes: X{X.shape}, y_direction{y_direction.shape}, "
                        f"y_ohlc{y_ohlc.shape}, y_volatility{y_volatility.shape}")
        self.logger.info(f"Direction scheme: {direction_scheme}, Expected classes: {expected_classes}")
        
        return X, y_direction, y_ohlc, y_volatility

    def _calculate_enhanced_volatility(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        Calculate enhanced volatility using multiple estimators.
        
        FIXED: Now calculates FORWARD-LOOKING volatility to avoid data leakage.
        For each time point t, calculates volatility over [t+1, t+horizon].
        
        Combines various volatility estimators:
        - Close-based realized volatility
        - Parkinson volatility (high-low range)
        - Garman-Klass volatility
        - Rogers-Satchell volatility
        
        Args:
            df: DataFrame with OHLC data
            horizon: Forecast horizon
            
        Returns:
            Combined volatility array (forward-looking)
        """
        vol_estimators = {}
        
        # Close-based volatility (always available)
        if 'close' in df.columns:
            # FIXED: Calculate forward-looking volatility
            # First calculate rolling volatility, then shift it backward by horizon periods
            # This gives us the volatility of the NEXT horizon periods
            historical_vol = df['close'].pct_change().rolling(horizon).std()
            vol_estimators['close'] = historical_vol.shift(-horizon)
        
        # Advanced volatility estimators (if available from feature engineering)
        for vol_type in ['parkinson_vol', 'gk_vol', 'rs_vol']:
            if vol_type in df.columns:
                # FIXED: Also shift these to be forward-looking
                historical_vol = df[vol_type].rolling(horizon).mean()
                vol_estimators[vol_type] = historical_vol.shift(-horizon)
        
        if not vol_estimators:
            # Fallback
            historical_vol = df['close'].pct_change().rolling(horizon).std()
            vol_estimators['close'] = historical_vol.shift(-horizon)
        
        # Weighted combination
        weights = self.config['data'].get('volatility_weights', {
            'close': 0.4,
            'parkinson_vol': 0.3,
            'gk_vol': 0.2,
            'rs_vol': 0.1
        })
        
        combined_vol = pd.Series(0, index=df.index)
        total_weight = 0
        
        for vol_type, vol_series in vol_estimators.items():
            weight = weights.get(vol_type, 0.1)
            combined_vol += weight * vol_series.fillna(0)
            total_weight += weight
        
        # Normalize weights
        if total_weight > 0:
            combined_vol /= total_weight
        
        # Handle NaN values - forward fill for end of series, then backward fill, then zero
        combined_vol = combined_vol.ffill().bfill().fillna(0)
        
        return combined_vol.values.astype(np.float32)
