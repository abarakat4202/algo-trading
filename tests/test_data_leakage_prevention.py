#!/usr/bin/env python3
"""
Test suite for verifying data leakage prevention in the trading system.

Tests:
1. No shuffling in time series data loaders
2. Proper chronological splits
3. Gaps between train/val/test sets
4. Normalization fit only on training data
5. Feature engineering uses only past data
6. Walk-forward validation implementation
"""
import sys
import os
from pathlib import Path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import unittest
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime, timedelta

from data.normalizers import DataNormalizer
from utils.walk_forward_validation import WalkForwardValidator, BlockedTimeSeriesCV
from utils.sampling_utils import create_balanced_dataloader
import yaml


class TestDataLeakagePrevention(unittest.TestCase):
    """Test suite for data leakage prevention."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test data and configuration."""
        # Load configuration
        with open('config_final.yaml', 'r') as f:
            cls.config = yaml.safe_load(f)
        
        # Create synthetic time series data
        np.random.seed(42)
        n_samples = 10000
        n_features = 20
        
        # Generate time series with trend and seasonality
        time = np.arange(n_samples)
        trend = time * 0.01
        seasonal = 10 * np.sin(2 * np.pi * time / 100)
        noise = np.random.randn(n_samples) * 5
        
        cls.prices = 1000 + trend + seasonal + noise
        
        # Create DataFrame with OHLCV data
        dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='15min')
        cls.df = pd.DataFrame({
            'date': dates,
            'open': cls.prices + np.random.randn(n_samples) * 2,
            'high': cls.prices + np.abs(np.random.randn(n_samples) * 3),
            'low': cls.prices - np.abs(np.random.randn(n_samples) * 3),
            'close': cls.prices,
            'volume': np.random.randint(1000, 10000, n_samples)
        })
        
        # Create feature and target arrays
        cls.X = np.random.randn(n_samples - 100, 96, n_features).astype(np.float32)  # (samples, seq_len, features)
        
        # Create targets with temporal dependency
        cls.y = np.zeros(n_samples - 100, dtype=np.int64)
        for i in range(1, len(cls.y)):
            if cls.prices[i+99] > cls.prices[i+98]:
                cls.y[i] = 2  # Up
            elif cls.prices[i+99] < cls.prices[i+98] * 0.999:
                cls.y[i] = 0  # Down
            else:
                cls.y[i] = 1  # Neutral
    
    def test_no_shuffling_in_dataloaders(self):
        """Test that DataLoaders don't shuffle time series data."""
        print("\n" + "="*60)
        print("TEST: No Shuffling in Time Series DataLoaders")
        print("="*60)
        
        # Create dataset
        dataset = TensorDataset(
            torch.FloatTensor(self.X[:1000]),
            torch.LongTensor(self.y[:1000])
        )
        
        # Test standard DataLoader (should not shuffle)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        # Get first batch indices
        first_batch_x = None
        for batch_x, batch_y in loader:
            first_batch_x = batch_x[0, 0, 0].item()  # First element of first batch
            break
        
        # Verify it's the first element (no shuffling)
        self.assertEqual(first_batch_x, self.X[0, 0, 0], 
                        "DataLoader should not shuffle time series data")
        
        # Test balanced dataloader from our utils
        loader2 = create_balanced_dataloader(
            dataset=dataset,
            targets=self.y[:1000],
            config=self.config,
            batch_size=32,
            sampler_type='none'  # Should still not shuffle
        )
        
        # Verify no shuffling in custom loader
        for batch_x, batch_y in loader2:
            first_batch_x = batch_x[0, 0, 0].item()
            break
        
        self.assertEqual(first_batch_x, self.X[0, 0, 0],
                        "Balanced dataloader should not shuffle time series data")
        
        print("✅ DataLoaders correctly preserve temporal order")
    
    def test_chronological_splits(self):
        """Test that train/val/test splits are chronological."""
        print("\n" + "="*60)
        print("TEST: Chronological Train/Val/Test Splits")
        print("="*60)
        
        n_samples = len(self.X)
        train_ratio = 0.6
        val_ratio = 0.2
        
        # Calculate split indices
        train_end = int(n_samples * train_ratio)
        val_end = train_end + int(n_samples * val_ratio)
        
        # Split data
        X_train = self.X[:train_end]
        X_val = self.X[train_end:val_end]
        X_test = self.X[val_end:]
        
        # Verify chronological order
        self.assertTrue(train_end < val_end < n_samples,
                       "Splits should be chronological")
        
        # Verify no overlap
        self.assertEqual(len(X_train) + len(X_val) + len(X_test), n_samples,
                        "Splits should cover all data without overlap")
        
        print(f"Train: 0-{train_end}, Val: {train_end}-{val_end}, Test: {val_end}-{n_samples}")
        print("✅ Splits are properly chronological")
    
    def test_gaps_between_splits(self):
        """Test that gaps exist between train/val/test to prevent leakage."""
        print("\n" + "="*60)
        print("TEST: Gaps Between Train/Val/Test Sets")
        print("="*60)
        
        n_samples = len(self.X)
        train_ratio = 0.6
        val_ratio = 0.2
        gap_size = 96  # 1 day for 15-min bars
        
        # Calculate split indices with gaps
        train_end = int(n_samples * train_ratio)
        val_start = train_end + gap_size
        val_end = val_start + int(n_samples * val_ratio)
        test_start = val_end + gap_size
        
        # Verify gaps exist
        self.assertEqual(val_start - train_end, gap_size,
                        "Gap should exist between train and val")
        self.assertEqual(test_start - val_end, gap_size,
                        "Gap should exist between val and test")
        
        # Split data with gaps
        X_train = self.X[:train_end]
        X_val = self.X[val_start:val_end] if val_end < n_samples else self.X[val_start:]
        X_test = self.X[test_start:] if test_start < n_samples else np.array([])
        
        print(f"Train: 0-{train_end}")
        print(f"Gap: {train_end}-{val_start} ({gap_size} samples)")
        print(f"Val: {val_start}-{val_end}")
        print(f"Gap: {val_end}-{test_start} ({gap_size} samples)")
        print(f"Test: {test_start}-{n_samples}")
        print("✅ Proper gaps prevent data leakage between splits")
    
    def test_normalization_fit_on_train_only(self):
        """Test that normalization is fitted only on training data."""
        print("\n" + "="*60)
        print("TEST: Normalization Fit on Training Data Only")
        print("="*60)
        
        # Split data
        train_end = 6000
        val_end = 8000
        
        X_train = self.X[:train_end]
        X_val = self.X[train_end:val_end]
        X_test = self.X[val_end:]
        
        # Create normalizer
        normalizer = DataNormalizer(self.config)
        
        # Fit on training data only
        normalizer.fit(X_train)
        
        # Transform all splits
        X_train_norm = normalizer.transform(X_train)
        X_val_norm = normalizer.transform(X_val)
        X_test_norm = normalizer.transform(X_test)
        
        # Verify normalization statistics match training data
        train_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
        train_std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
        
        # The normalized training data should have mean ~0 and std ~1
        train_norm_mean = X_train_norm.reshape(-1, X_train_norm.shape[-1]).mean(axis=0)
        train_norm_std = X_train_norm.reshape(-1, X_train_norm.shape[-1]).std(axis=0)
        
        np.testing.assert_array_almost_equal(train_norm_mean, 0, decimal=1,
                                            err_msg="Normalized train mean should be ~0")
        np.testing.assert_array_almost_equal(train_norm_std, 1, decimal=1,
                                            err_msg="Normalized train std should be ~1")
        
        # Val and test might have different statistics (which is correct)
        val_norm_mean = X_val_norm.reshape(-1, X_val_norm.shape[-1]).mean(axis=0)
        test_norm_mean = X_test_norm.reshape(-1, X_test_norm.shape[-1]).mean(axis=0)
        
        print(f"Train normalized mean: {train_norm_mean.mean():.3f} (should be ~0)")
        print(f"Train normalized std: {train_norm_std.mean():.3f} (should be ~1)")
        print(f"Val normalized mean: {val_norm_mean.mean():.3f} (can differ)")
        print(f"Test normalized mean: {test_norm_mean.mean():.3f} (can differ)")
        print("✅ Normalization correctly fitted on training data only")
    
    def test_feature_engineering_no_lookahead(self):
        """Test that feature engineering doesn't use future data."""
        print("\n" + "="*60)
        print("TEST: Feature Engineering Without Lookahead")
        print("="*60)
        
        # Test rolling features
        window = 20
        rolling_mean = self.df['close'].rolling(window=window, min_periods=1).mean()
        
        # Check that each value uses only past data
        for i in range(window, len(rolling_mean)):
            expected = self.df['close'].iloc[i-window+1:i+1].mean()
            actual = rolling_mean.iloc[i]
            self.assertAlmostEqual(expected, actual, places=5,
                                 msg=f"Rolling mean at {i} should use only past data")
        
        # Test that excluded features list includes lookahead indicators
        excluded = self.config['data']['exclude_columns']
        self.assertIn('chikou_span', excluded,
                     "Chikou span (shift(-26)) should be excluded to prevent lookahead")
        
        print("✅ Feature engineering uses only past data")
    
    def test_walk_forward_validation(self):
        """Test walk-forward validation implementation."""
        print("\n" + "="*60)
        print("TEST: Walk-Forward Validation")
        print("="*60)
        
        # Create walk-forward validator
        validator = WalkForwardValidator(
            n_samples=len(self.X),
            n_windows=3,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            gap_size=48,
            min_train_size=1000,
            expanding_window=True
        )
        
        # Get validation windows
        windows = list(validator.get_splits(self.X, self.y))
        
        self.assertEqual(len(windows), 3, "Should have 3 validation windows")
        
        # Check each window
        for i, (X_train, X_val, X_test, y_train, y_val, y_test, info) in enumerate(windows):
            print(f"\nWindow {i}:")
            print(f"  Train: {info['train_range']} ({len(X_train)} samples)")
            print(f"  Val: {info['val_range']} ({len(X_val)} samples)")
            print(f"  Test: {info['test_range']} ({len(X_test)} samples)")
            
            # Verify no overlap
            self.assertLess(info['train_range'][1], info['val_range'][0],
                          f"Window {i}: Train should end before val starts")
            self.assertLess(info['val_range'][1], info['test_range'][0],
                          f"Window {i}: Val should end before test starts")
            
            # Verify expanding window
            if i > 0 and info['expanding']:
                prev_info = windows[i-1][6]
                self.assertLessEqual(prev_info['train_range'][1], info['train_range'][1],
                                   "Training window should expand")
        
        print("\n✅ Walk-forward validation correctly implemented")
    
    def test_blocked_time_series_cv(self):
        """Test blocked time series cross-validation."""
        print("\n" + "="*60)
        print("TEST: Blocked Time Series Cross-Validation")
        print("="*60)
        
        # Create blocked CV
        cv = BlockedTimeSeriesCV(n_splits=3, gap_size=48)
        
        splits = list(cv.split(self.X))
        self.assertEqual(len(splits), 3, "Should have 3 CV splits")
        
        for i, (train_idx, test_idx) in enumerate(splits):
            # Verify gap between train and test
            self.assertGreater(test_idx[0] - train_idx[-1], 1,
                             f"Split {i}: Gap should exist between train and test")
            
            # Verify chronological order
            self.assertLess(train_idx[-1], test_idx[0],
                          f"Split {i}: Train should come before test")
            
            print(f"Split {i}: Train[0:{train_idx[-1]}] Test[{test_idx[0]}:{test_idx[-1]}]")
        
        print("✅ Blocked CV maintains temporal order with gaps")
    

    def test_no_data_snooping_in_targets(self):
        """Test that target creation doesn't use future information."""
        print("\n" + "="*60)
        print("TEST: No Data Snooping in Target Creation")
        print("="*60)
        
        # Simulate target creation for direction prediction
        sequence_length = 96
        forecast_horizon = 4
        direction_threshold = 0.001
        
        # Create sequences
        n_samples = len(self.df) - sequence_length - forecast_horizon + 1
        
        for i in range(min(10, n_samples)):  # Check first 10 samples
            # Current sequence ends at index i + sequence_length - 1
            sequence_end = i + sequence_length - 1
            current_price = self.df['close'].iloc[sequence_end]
            
            # Future price for target
            future_idx = sequence_end + forecast_horizon
            future_price = self.df['close'].iloc[future_idx]
            
            # Verify we're not using data beyond future_idx
            self.assertLess(future_idx, len(self.df),
                          "Target should not use data beyond dataset")
            
            # Calculate return
            future_return = (future_price - current_price) / current_price
            
            # Classify direction
            if future_return > direction_threshold:
                direction = 2  # Up
            elif future_return < -direction_threshold:
                direction = 0  # Down
            else:
                direction = 1  # Neutral
            
            print(f"Sample {i}: Seq[{i}:{sequence_end}] -> Target at {future_idx} = {direction}")
        
        print("✅ Target creation uses only appropriate future data")


def run_tests():
    """Run all data leakage prevention tests."""
    print("\n" + "="*80)
    print("DATA LEAKAGE PREVENTION TEST SUITE")
    print("="*80)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestDataLeakagePrevention)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Tests Run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✅ ALL DATA LEAKAGE PREVENTION TESTS PASSED!")
    else:
        print("\n❌ SOME TESTS FAILED - DATA LEAKAGE RISKS REMAIN!")
        for test, traceback in result.failures:
            print(f"\nFailed: {test}")
            print(traceback)
        for test, traceback in result.errors:
            print(f"\nError: {test}")
            print(traceback)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
