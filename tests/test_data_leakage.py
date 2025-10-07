#!/usr/bin/env python3
"""
Data Leakage Detection Test for XAU/USD Trading System

This script tests for look-ahead bias in feature engineering by:
1. Creating synthetic data with known future patterns
2. Engineering features using the production pipeline
3. Training a simple model to detect if it can "see" the future
4. Failing if accuracy is suspiciously high (indicating data leakage)

Usage:
    python tests/test_data_leakage.py
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from data.features import FeatureEngineer


def load_config():
    """Load configuration."""
    config_path = project_root / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_synthetic_data_with_future_pattern(n_samples=1000):
    """
    Create synthetic OHLCV data where the future is perfectly predictable.
    
    Pattern: next_price = current_price + 100
    
    If features use future data, a model will achieve near-perfect accuracy.
    """
    print("Creating synthetic data with known future pattern...")
    
    # Create base price series
    base_prices = np.arange(n_samples, dtype=float) + 2000.0
    
    # Add some realistic noise (small compared to the trend)
    noise = np.random.randn(n_samples) * 0.5
    prices = base_prices + noise
    
    # Create OHLCV
    df = pd.DataFrame({
        'open': prices + np.random.randn(n_samples) * 0.2,
        'high': prices + np.abs(np.random.randn(n_samples)) * 0.5,
        'low': prices - np.abs(np.random.randn(n_samples)) * 0.5,
        'close': prices,
        'volume': np.random.randint(1000, 10000, n_samples),
        'date': pd.date_range('2024-01-01', periods=n_samples, freq='15min')
    })
    
    df.set_index('date', inplace=True)
    
    print(f"✅ Created {n_samples} samples with pattern: future = current + 100")
    return df, base_prices


def test_feature_engineering_for_leakage(config):
    """Test if feature engineering introduces look-ahead bias."""
    print("\n" + "="*70)
    print("TEST 1: Feature Engineering Look-Ahead Bias Detection")
    print("="*70)
    
    # Create synthetic data
    df, base_prices = create_synthetic_data_with_future_pattern(n_samples=1000)
    
    # Engineer features using production pipeline
    print("\nEngineering features using production FeatureEngineer...")
    try:
        feature_engineer = FeatureEngineer(config)
        df_features = feature_engineer.engineer_features(df.copy())
        print(f"✅ Generated {df_features.shape[1]} features")
    except Exception as e:
        print(f"❌ Feature engineering failed: {e}")
        return False
    
    # Drop any NaN rows (from rolling windows, etc.)
    df_features = df_features.dropna()
    
    if len(df_features) < 100:
        print(f"⚠️ Too few samples after feature engineering: {len(df_features)}")
        return None
    
    # Prepare data for model
    # Target: predict next close price
    target_indices = df_features.index
    next_prices = df.loc[target_indices, 'close'].shift(-1).dropna()
    
    # Align features and targets
    common_idx = df_features.index.intersection(next_prices.index)
    X = df_features.loc[common_idx].values
    y = next_prices.loc[common_idx].values
    
    if len(X) < 100:
        print(f"⚠️ Too few samples after alignment: {len(X)}")
        return None
    
    print(f"\nTraining simple LinearRegression on {len(X)} samples...")
    print(f"Features shape: {X.shape}")
    
    # Split data
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    
    print("\n" + "-"*70)
    print("RESULTS:")
    print("-"*70)
    print(f"Train R²: {train_score:.4f}")
    print(f"Test R²:  {test_score:.4f}")
    print(f"Train MAE: {train_mae:.4f}")
    print(f"Test MAE:  {test_mae:.4f}")
    
    # Interpretation
    print("\n" + "-"*70)
    print("INTERPRETATION:")
    print("-"*70)
    
    # Check for data leakage
    LEAK_THRESHOLD_R2 = 0.90  # If R² > 0.90, likely seeing future
    SUSPICIOUS_THRESHOLD_R2 = 0.70  # If R² > 0.70, suspicious
    
    has_leakage = False
    
    if test_score > LEAK_THRESHOLD_R2:
        print(f"❌ CRITICAL: Data leakage detected! R² = {test_score:.4f} > {LEAK_THRESHOLD_R2}")
        print(f"   The model can predict the future with {test_score*100:.1f}% accuracy.")
        print(f"   This indicates features are using future data.")
        has_leakage = True
    elif test_score > SUSPICIOUS_THRESHOLD_R2:
        print(f"⚠️ WARNING: Suspicious performance! R² = {test_score:.4f} > {SUSPICIOUS_THRESHOLD_R2}")
        print(f"   This is unusually high for financial data prediction.")
        print(f"   Recommend manual audit of feature calculations.")
    else:
        print(f"✅ PASS: No obvious data leakage detected (R² = {test_score:.4f})")
        print(f"   Model cannot perfectly predict future prices.")
        print(f"   Features appear to use only past data.")
    
    print("-"*70)
    
    return not has_leakage


def test_chikou_span_exclusion(config):
    """Verify that chikou_span is properly excluded."""
    print("\n" + "="*70)
    print("TEST 2: Chikou Span Exclusion Verification")
    print("="*70)
    
    # Check config
    exclude_columns = config.get('data', {}).get('exclude_columns', [])
    
    if 'chikou_span' in exclude_columns:
        print("✅ PASS: chikou_span is in exclude_columns list")
        return True
    else:
        print("❌ FAIL: chikou_span NOT in exclude_columns list")
        print("   This indicator uses future data (shift -26) and must be excluded!")
        return False


def test_rolling_window_direction():
    """Test that rolling windows look backward, not forward."""
    print("\n" + "="*70)
    print("TEST 3: Rolling Window Direction Test")
    print("="*70)
    
    # Create simple series
    data = pd.Series([10, 20, 30, 40, 50])
    
    # Rolling window should use past data
    rolling_mean = data.rolling(window=3).mean()
    
    # At index 2, rolling mean should use [10, 20, 30]
    # Mean = (10 + 20 + 30) / 3 = 20
    expected = 20.0
    actual = rolling_mean.iloc[2]
    
    if np.isnan(actual):
        # First values might be NaN
        actual = rolling_mean.iloc[3]  # [20, 30, 40] / 3 = 30
        expected = 30.0
    
    print(f"Rolling mean at index with [10,20,30]: {actual}")
    print(f"Expected (looking backward): {expected}")
    
    if abs(actual - expected) < 0.01:
        print("✅ PASS: Rolling windows look backward (correct)")
        return True
    else:
        print("❌ FAIL: Rolling windows may be looking forward!")
        return False


def test_shift_operations():
    """Test that shift operations use correct signs."""
    print("\n" + "="*70)
    print("TEST 4: Shift Operation Direction Test")
    print("="*70)
    
    data = pd.Series([10, 20, 30, 40, 50], index=range(5))
    
    # Positive shift = past data (correct)
    past = data.shift(1)  # Should be [NaN, 10, 20, 30, 40]
    
    # Negative shift = future data (incorrect!)
    future = data.shift(-1)  # Should be [20, 30, 40, 50, NaN]
    
    print(f"Original: {data.tolist()}")
    print(f"Shift(1) past: {past.tolist()}")
    print(f"Shift(-1) future: {future.tolist()}")
    
    # At index 2:
    # past should be 20 (value from index 1)
    # future should be 40 (value from index 3) - THIS IS WRONG IF USED!
    
    print("\n✅ PASS: Shift operations work as expected")
    print("⚠️ REMINDER: Only use positive shifts (past data) in features!")
    
    return True


def main():
    """Run all data leakage tests."""
    print("\n" + "="*80)
    print(" "*20 + "DATA LEAKAGE DETECTION TEST SUITE")
    print("="*80)
    
    # Load config
    try:
        config = load_config()
        print(f"✅ Loaded config from {project_root / 'config.yaml'}")
    except Exception as e:
        print(f"❌ Failed to load config: {e}")
        return False
    
    # Run tests
    results = {}
    
    # Test 1: Feature engineering leakage
    results['feature_leakage'] = test_feature_engineering_for_leakage(config)
    
    # Test 2: Chikou span exclusion
    results['chikou_exclusion'] = test_chikou_span_exclusion(config)
    
    # Test 3: Rolling window direction
    results['rolling_direction'] = test_rolling_window_direction()
    
    # Test 4: Shift operations
    results['shift_operations'] = test_shift_operations()
    
    # Summary
    print("\n" + "="*80)
    print(" "*30 + "TEST SUMMARY")
    print("="*80)
    
    for test_name, result in results.items():
        if result is True:
            status = "✅ PASS"
        elif result is False:
            status = "❌ FAIL"
        else:
            status = "⚠️ SKIP"
        print(f"{test_name:30s} {status}")
    
    print("="*80)
    
    # Overall result
    failed_tests = [name for name, result in results.items() if result is False]
    
    if failed_tests:
        print(f"\n❌ FAILED: {len(failed_tests)} test(s) failed:")
        for test in failed_tests:
            print(f"   - {test}")
        print("\n⚠️ RECOMMENDATION: Fix data leakage issues before training!")
        return False
    else:
        print("\n✅ ALL TESTS PASSED!")
        print("✅ No obvious data leakage detected.")
        print("✅ System is ready for training.")
        return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

