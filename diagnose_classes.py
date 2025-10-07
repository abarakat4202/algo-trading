#!/usr/bin/env python3
"""Diagnostic script to analyze class distribution and thresholds."""
import sys
from pathlib import Path

from core import app
from data.interfaces import IDataPipelineOrchestrator
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import yaml
from utils.target_utils import get_class_distribution, get_class_names_for_scheme

# Load config
app.boot('config_1years_gpu.yaml')
config = app.config

print("="*80)
print("DIRECTION CLASSIFICATION DIAGNOSTIC")
print("="*80)

# Config info
scheme = config['data'].get('direction_classification', 'multi_class')
threshold = config['data'].get('direction_threshold', 0.002)
strong_threshold = config['data'].get('strong_direction_threshold', threshold)
weak_threshold = config['data'].get('weak_direction_threshold', threshold * 0.5)

print(f"\n📊 Configuration:")
print(f"  Scheme: {scheme}")
print(f"  Direction threshold: {threshold:.6f} ({threshold*100:.4f}%)")
if scheme == 'multi_class':
    print(f"  Strong threshold: {strong_threshold:.6f} ({strong_threshold*100:.4f}%)")
    print(f"  Weak threshold: {weak_threshold:.6f} ({weak_threshold*100:.4f}%)")

# Load data
training_file = config['data'].get('training_file', 'data/raw/xauusd_15m.csv')
print(f"\n📁 Data file: {training_file}")

try:
    # Check if file exists
    if not Path(training_file).exists():
        print(f"❌ File not found: {training_file}")
        print("\nAvailable data files:")
        data_dir = Path('data/raw')
        for f in data_dir.glob('*.csv'):
            print(f"  - {f}")
        sys.exit(1)
    
    
    orchestrator = app.make(IDataPipelineOrchestrator)
    
    # Load and process data
    print("\n⏳ Loading and processing data...")
    df = orchestrator.load_and_preprocess_data(training_file)
    df = orchestrator.engineer_features(df)
    
    # Analyze price movements
    close_prices = df['close'].values
    returns = np.diff(close_prices) / close_prices[:-1]
    
    print(f"\n📈 Price Movement Statistics:")
    print(f"  Total samples: {len(returns):,}")
    print(f"  Mean return: {np.mean(returns)*100:.4f}%")
    print(f"  Std return: {np.std(returns)*100:.4f}%")
    print(f"  Min return: {np.min(returns)*100:.4f}%")
    print(f"  Max return: {np.max(returns)*100:.4f}%")
    
    # Percentiles
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    print(f"\n📊 Return Percentiles:")
    for p in percentiles:
        val = np.percentile(returns, p)
        print(f"  {p:3d}%: {val*100:7.4f}%")
    
    # Create targets
    print("\n⏳ Creating targets...")
    X, y_direction, y_ohlc, y_volatility = orchestrator.create_sequences_and_targets(df)
    
    # Analyze class distribution
    distribution = get_class_distribution(y_direction, scheme)
    class_names = get_class_names_for_scheme(scheme)
    
    print(f"\n🎯 Target Class Distribution:")
    for name in class_names:
        info = distribution[name]
        print(f"  {name:12s}: {info['count']:7,} samples ({info['percentage']:6.2f}%)")
    print(f"  Imbalance Ratio: {distribution['imbalance_ratio']:.2f}")
    
    # Threshold analysis
    print(f"\n🔍 Threshold Analysis:")
    
    # Simulate different thresholds
    test_thresholds = [0.0001, 0.0002, 0.0004, 0.0008, 0.001, 0.002, 0.003, 0.005]
    
    sequence_length = config['data'].get('sequence_length', 96)
    horizon = config['data'].get('forecast_horizon', 4)
    
    print(f"\nSimulating class distributions with different thresholds (horizon={horizon}):")
    print(f"{'Threshold':>10} | {'Down %':>8} | {'Neutral %':>10} | {'Up %':>8} | {'Ratio':>8}")
    print("-" * 50)
    
    for test_thresh in test_thresholds:
        # Calculate future returns for the given horizon
        future_returns = []
        for i in range(len(close_prices) - horizon):
            current_price = close_prices[i]
            future_price = close_prices[i + horizon]
            ret = (future_price - current_price) / current_price
            future_returns.append(ret)
        
        future_returns = np.array(future_returns)
        
        if scheme == 'ternary':
            down_count = np.sum(future_returns < -test_thresh)
            up_count = np.sum(future_returns > test_thresh)
            neutral_count = len(future_returns) - down_count - up_count
            
            down_pct = down_count / len(future_returns) * 100
            neutral_pct = neutral_count / len(future_returns) * 100
            up_pct = up_count / len(future_returns) * 100
            
            # Calculate imbalance ratio
            counts = [down_count, neutral_count, up_count]
            max_count = max(counts)
            min_count = max(min(counts), 1)
            ratio = max_count / min_count
            
            marker = " <-- current" if abs(test_thresh - threshold) < 1e-6 else ""
            print(f"{test_thresh:10.6f} | {down_pct:8.2f} | {neutral_pct:10.2f} | {up_pct:8.2f} | {ratio:8.2f}{marker}")
    
    print("\n💡 Recommendations:")
    if distribution['imbalance_ratio'] > 3:
        print("  ⚠️  Severe class imbalance detected!")
        print("  Consider:")
        print("  1. Adjusting direction_threshold to balance classes")
        print("  2. Using balanced sampling or class weights")
        print("  3. Enabling focal loss or asymmetric loss")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
