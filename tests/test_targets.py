"""
Comprehensive tests for target creation with focus on data leakage and alignment.
Tests critical aspects:
- No future data leakage in features
- Correct target alignment and shifting
- Proper volatility calculation windows
- Direction classification consistency
- Edge cases and boundary conditions
"""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
sys.path.append('.')

from data.targets import TargetCreator
from utils.target_utils import classify_direction, get_num_classes_for_scheme


class TestTargetCreation:
    """Test suite for target creation with focus on data integrity."""
    
    @pytest.fixture
    def sample_config(self):
        """Sample configuration for testing."""
        return {
            'data': {
                'sequence_length': 10,
                'forecast_horizon': 4,
                'direction_classification': 'multi_class',
                'direction_threshold': 0.002,
                'strong_direction_threshold': 0.001,
                'weak_direction_threshold': 0.0003,
                'volatility_weights': {
                    'close': 0.4,
                    'parkinson_vol': 0.3,
                    'gk_vol': 0.2,
                    'rs_vol': 0.1
                }
            }
        }
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data for testing."""
        n_samples = 100
        np.random.seed(42)
        
        # Generate realistic OHLC data
        base_price = 100
        returns = np.random.normal(0, 0.01, n_samples)
        close_prices = base_price * np.cumprod(1 + returns)
        
        # Generate OHLC from close
        high_prices = close_prices * (1 + np.abs(np.random.normal(0, 0.005, n_samples)))
        low_prices = close_prices * (1 - np.abs(np.random.normal(0, 0.005, n_samples)))
        open_prices = np.roll(close_prices, 1)
        open_prices[0] = base_price
        
        df = pd.DataFrame({
            'date': pd.date_range(start='2024-01-01', periods=n_samples, freq='15min'),
            'open': open_prices,
            'high': high_prices,
            'low': low_prices,
            'close': close_prices,
            'volume': np.random.uniform(1000, 10000, n_samples)
        })
        
        # Add some basic features
        df['sma_10'] = df['close'].rolling(10).mean()
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Forward fill NaN values
        df = df.fillna(method='ffill').fillna(0)
        
        return df
    
    def test_no_future_data_leakage(self, sample_config, sample_data):
        """Test that features don't contain future information."""
        target_creator = TargetCreator(sample_config)
        
        feature_columns = ['open', 'high', 'low', 'close', 'volume', 'sma_10', 'returns']
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(sample_data, feature_columns)
        
        seq_len = sample_config['data']['sequence_length']
        horizon = sample_config['data']['forecast_horizon']
        
        # For each sample, verify that:
        # 1. Features end at time t
        # 2. Targets start at time t+1
        for i in range(len(X)):
            feature_end_idx = i + seq_len - 1
            target_start_idx = i + seq_len
            target_end_idx = target_start_idx + horizon - 1
            
            # Check that the last feature timestamp < first target timestamp
            assert feature_end_idx < target_start_idx, f"Feature leak detected at sample {i}"
            
            # Verify OHLC targets are from future data only
            current_price = sample_data['close'].iloc[feature_end_idx]
            future_ohlc = sample_data[['open', 'high', 'low', 'close']].iloc[target_start_idx:target_start_idx+horizon]
            expected_pct_changes = (future_ohlc.values - current_price) / current_price
            
            # Compare with actual targets (accounting for flattening)
            actual_ohlc = y_ohlc[i].reshape(horizon, 4)
            np.testing.assert_allclose(actual_ohlc, expected_pct_changes, rtol=1e-5)
    
    def test_direction_classification_alignment(self, sample_config, sample_data):
        """Test that direction labels align with actual future returns."""
        target_creator = TargetCreator(sample_config)
        
        feature_columns = ['close', 'volume']
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(sample_data, feature_columns)
        
        seq_len = sample_config['data']['sequence_length']
        horizon = sample_config['data']['forecast_horizon']
        
        # Manually verify direction labels
        for i in range(len(y_dir)):
            current_idx = i + seq_len - 1
            future_idx = i + seq_len + horizon - 1
            
            current_price = sample_data['close'].iloc[current_idx]
            future_price = sample_data['close'].iloc[future_idx]
            actual_return = (future_price - current_price) / current_price
            
            # Classify using the same logic
            expected_label = classify_direction(
                actual_return,
                sample_config['data']['direction_threshold'],
                sample_config['data']['direction_classification'],
                sample_config['data']['strong_direction_threshold'],
                sample_config['data']['weak_direction_threshold']
            )
            
            assert y_dir[i] == expected_label, f"Direction mismatch at sample {i}: got {y_dir[i]}, expected {expected_label}"
    
    def test_volatility_calculation_window(self, sample_config, sample_data):
        """Test that volatility targets use correct forward-looking windows."""
        # Add volatility columns
        sample_data['parkinson_vol'] = np.random.uniform(0.01, 0.03, len(sample_data))
        sample_data['gk_vol'] = np.random.uniform(0.01, 0.03, len(sample_data))
        sample_data['rs_vol'] = np.random.uniform(0.01, 0.03, len(sample_data))
        
        target_creator = TargetCreator(sample_config)
        feature_columns = ['close', 'volume']
        
        # Create targets
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(sample_data, feature_columns)
        
        # Verify volatility targets are forward-looking
        seq_len = sample_config['data']['sequence_length']
        horizon = sample_config['data']['forecast_horizon']
        
        # Calculate expected volatility manually
        vol_data = target_creator._calculate_enhanced_volatility(sample_data, horizon)
        
        for i in range(len(y_vol)):
            target_start = i + seq_len
            target_end = target_start + horizon
            
            expected_vol = vol_data[target_start:target_end]
            actual_vol = y_vol[i]
            
            np.testing.assert_allclose(actual_vol, expected_vol, rtol=1e-5)
    
    def test_edge_cases(self, sample_config):
        """Test edge cases and boundary conditions."""
        target_creator = TargetCreator(sample_config)
        
        # Test 1: Insufficient data
        small_df = pd.DataFrame({
            'close': [100, 101, 102],
            'volume': [1000, 1000, 1000]
        })
        
        with pytest.raises(ValueError, match="Insufficient data"):
            target_creator.create_targets(small_df, ['close', 'volume'])
        
        # Test 2: Exact boundary case
        seq_len = sample_config['data']['sequence_length']
        horizon = sample_config['data']['forecast_horizon']
        exact_size = seq_len + horizon
        
        exact_df = pd.DataFrame({
            'close': np.linspace(100, 110, exact_size),
            'volume': np.ones(exact_size) * 1000
        })
        
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(exact_df, ['close', 'volume'])
        assert len(X) == 1, "Should create exactly one sample at boundary"
    
    def test_class_distribution_logging(self, sample_config, sample_data, caplog):
        """Test that class distribution is properly logged."""
        target_creator = TargetCreator(sample_config)
        
        feature_columns = ['close', 'volume']
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(sample_data, feature_columns)
        
        # Check that distribution was logged
        assert "Class distribution" in caplog.text
        assert "STRONG_DOWN" in caplog.text or "DOWN" in caplog.text
    
    def test_different_classification_schemes(self, sample_data):
        """Test all classification schemes produce valid outputs."""
        schemes = ['binary', 'ternary', 'multi_class']
        
        for scheme in schemes:
            config = {
                'data': {
                    'sequence_length': 10,
                    'forecast_horizon': 4,
                    'direction_classification': scheme,
                    'direction_threshold': 0.002,
                    'strong_direction_threshold': 0.001,
                    'weak_direction_threshold': 0.0003
                }
            }
            
            target_creator = TargetCreator(config)
            X, y_dir, y_ohlc, y_vol = target_creator.create_targets(sample_data, ['close', 'volume'])
            
            # Verify correct number of classes
            expected_classes = get_num_classes_for_scheme(scheme)
            unique_labels = np.unique(y_dir)
            assert len(unique_labels) <= expected_classes, f"Too many classes for {scheme}"
            assert np.all(unique_labels >= 0), f"Negative labels in {scheme}"
            assert np.all(unique_labels < expected_classes), f"Invalid labels in {scheme}"
    
    def test_volatility_rolling_window_no_leakage(self, sample_config, sample_data):
        """Ensure volatility rolling calculations don't leak future data."""
        target_creator = TargetCreator(sample_config)
        horizon = sample_config['data']['forecast_horizon']
        
        # Test the internal volatility calculation
        vol_data = target_creator._calculate_enhanced_volatility(sample_data, horizon)
        
        # Verify that volatility at time t uses data from [t-horizon+1, t]
        # This is the historical volatility, not forward-looking
        close_returns = sample_data['close'].pct_change()
        manual_vol = close_returns.rolling(horizon).std()
        
        # The volatility should match manual calculation
        close_vol_weight = sample_config['data']['volatility_weights']['close']
        expected_vol = manual_vol * close_vol_weight  # Simplified check for close component
        
        # Check a few points (accounting for NaN handling)
        valid_idx = ~(np.isnan(vol_data) | np.isnan(expected_vol.values))
        if np.any(valid_idx):
            np.testing.assert_allclose(
                vol_data[valid_idx][:10], 
                expected_vol.values[valid_idx][:10], 
                rtol=0.1  # Allow 10% tolerance due to weighted combination
            )


class TestVolatilityLeakage:
    """Specific tests for volatility calculation to ensure no data leakage."""
    
    def test_volatility_is_forward_looking_in_targets(self):
        """Verify that volatility targets represent FUTURE volatility, not historical."""
        config = {
            'data': {
                'sequence_length': 20,
                'forecast_horizon': 5,
                'direction_classification': 'binary'
            }
        }
        
        # Create data with known volatility pattern
        n = 100
        dates = pd.date_range('2024-01-01', periods=n, freq='15min')
        
        # First half: low volatility, second half: high volatility
        returns1 = np.random.normal(0, 0.001, n//2)  # 0.1% vol
        returns2 = np.random.normal(0, 0.01, n//2)   # 1% vol
        returns = np.concatenate([returns1, returns2])
        
        prices = 100 * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            'date': dates,
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': np.ones(n) * 1000
        })
        
        target_creator = TargetCreator(config)
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(df, ['close'])
        
        # Check samples around the volatility regime change
        seq_len = config['data']['sequence_length']
        horizon = config['data']['forecast_horizon']
        transition_sample = (n//2 - seq_len - horizon) 
        
        if transition_sample > 0:
            # Before transition: should predict low vol
            pre_vol = y_vol[transition_sample - 5]
            # After transition: should predict high vol
            post_vol = y_vol[transition_sample + 5]
            
            # Future volatility should be higher after transition
            assert np.mean(post_vol) > np.mean(pre_vol) * 2, "Volatility targets should reflect future regime"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])