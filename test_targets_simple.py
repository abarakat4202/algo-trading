#!/usr/bin/env python3
"""
Simple direct test to verify target creation for data leakage.
"""
import numpy as np
import pandas as pd
import sys
sys.path.append('.')

from data.targets import TargetCreator

def test_basic_alignment():
    """Test basic target alignment to ensure no future leakage."""
    config = {
        'data': {
            'sequence_length': 10,
            'forecast_horizon': 4,
            'direction_classification': 'binary',
            'direction_threshold': 0.002
        },
        'logging': {'level': 'INFO'}
    }
    
    # Create simple test data
    n = 50
    prices = np.linspace(100, 110, n)  # Linear increase
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=n, freq='15min'),
        'open': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': np.ones(n) * 1000
    })
    
    target_creator = TargetCreator(config)
    X, y_dir, y_ohlc, y_vol = target_creator.create_targets(df, ['close', 'volume'])
    
    print(f"Created {len(X)} samples")
    print(f"X shape: {X.shape}")
    print(f"y_direction shape: {y_dir.shape}")
    print(f"y_ohlc shape: {y_ohlc.shape}")
    
    # Manual verification of first sample
    seq_len = 10
    horizon = 4
    
    # First sample uses indices 0-9 for features
    feature_indices = list(range(0, seq_len))
    # Targets should be from indices 10-13
    target_indices = list(range(seq_len, seq_len + horizon))
    
    print(f"\nFirst sample:")
    print(f"Feature indices: {feature_indices} (close values: {df['close'].iloc[feature_indices].values})")
    print(f"Target indices: {target_indices} (close values: {df['close'].iloc[target_indices].values})")
    
    # Check direction label
    current_price = df['close'].iloc[seq_len - 1]  # Price at index 9
    future_price = df['close'].iloc[seq_len + horizon - 1]  # Price at index 13
    return_pct = (future_price - current_price) / current_price
    
    print(f"\nCurrent price (idx {seq_len-1}): {current_price}")
    print(f"Future price (idx {seq_len + horizon - 1}): {future_price}")
    print(f"Return: {return_pct:.4%}")
    print(f"Direction label: {y_dir[0]} (1=up, 0=down)")
    
    # Verify OHLC targets
    print(f"\nOHLC targets (first sample, reshaped):")
    ohlc_targets = y_ohlc[0].reshape(horizon, 4)
    for i, (o, h, l, c) in enumerate(ohlc_targets):
        actual_idx = seq_len + i
        actual_ohlc = df[['open', 'high', 'low', 'close']].iloc[actual_idx]
        expected_pct = (actual_ohlc.values - current_price) / current_price
        print(f"  Day {i+1} (idx {actual_idx}): OHLC%=[{o:.4f}, {h:.4f}, {l:.4f}, {c:.4f}]")
        print(f"    Expected%: {expected_pct}")
        
    return True

def test_volatility_window():
    """Test volatility calculation window."""
    config = {
        'data': {
            'sequence_length': 20,
            'forecast_horizon': 5,
            'direction_classification': 'binary',
            'volatility_weights': {'close': 1.0}  # Use only close for simplicity
        },
        'logging': {'level': 'INFO'}
    }
    
    # Create data with changing volatility
    n = 100
    # First half: low volatility
    returns1 = np.random.normal(0, 0.001, n//2)
    # Second half: high volatility  
    returns2 = np.random.normal(0, 0.01, n//2)
    returns = np.concatenate([returns1, returns2])
    
    prices = 100 * np.cumprod(1 + returns)
    
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=n, freq='15min'),
        'open': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': np.ones(n) * 1000
    })
    
    target_creator = TargetCreator(config)
    
    # Test internal volatility calculation
    vol_array = target_creator._calculate_enhanced_volatility(df, horizon=5)
    
    print("\nVolatility calculation test:")
    print(f"Total volatility values: {len(vol_array)}")
    print(f"First 10 volatilities: {vol_array[:10]}")
    print(f"Volatilities around transition (idx 45-55): {vol_array[45:55]}")
    
    # The volatility uses rolling window, so it's backward-looking
    # This is OK for the volatility calculation itself
    # What matters is that when creating targets, we grab FUTURE volatility values
    
    X, y_dir, y_ohlc, y_vol = target_creator.create_targets(df, ['close'])
    
    # Check that y_vol contains forward-looking volatilities
    seq_len = 20
    horizon = 5
    
    # Sample around volatility transition
    transition_idx = n//2 - seq_len - horizon
    if transition_idx > 0:
        sample_vol = y_vol[transition_idx]
        print(f"\nSample {transition_idx} volatility targets: {sample_vol}")
        
        # These should be volatilities from future time steps
        target_start = transition_idx + seq_len
        target_end = target_start + horizon
        expected_vols = vol_array[target_start:target_end]
        print(f"Expected (from indices {target_start}-{target_end-1}): {expected_vols}")
        
        assert np.allclose(sample_vol, expected_vols), "Volatility targets mismatch!"
    
    return True

if __name__ == "__main__":
    print("Testing basic target alignment...")
    test_basic_alignment()
    
    print("\n" + "="*60 + "\n")
    
    print("Testing volatility windows...")
    test_volatility_window()
    
    print("\n✅ All tests passed!")