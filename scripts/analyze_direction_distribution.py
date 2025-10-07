#!/usr/bin/env python3
"""
Analyze direction distribution with different threshold configurations.
"""
import sys
import os
from pathlib import Path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
import numpy as np
import yaml
from collections import Counter

def analyze_price_movements(csv_file, horizon=4):
    """Analyze price movements in the dataset."""
    print(f"\n{'='*80}")
    print(f"ANALYZING PRICE MOVEMENTS IN {csv_file}")
    print(f"{'='*80}")
    
    # Load data
    df = pd.read_csv(csv_file, delimiter=';')
    print(f"Loaded {len(df)} rows")
    
    # Calculate returns for different horizons
    close_prices = df['close'].values
    returns = []
    
    for i in range(len(close_prices) - horizon):
        current_price = close_prices[i]
        future_price = close_prices[i + horizon]
        ret = (future_price - current_price) / current_price
        returns.append(ret)
    
    returns = np.array(returns)
    
    # Statistics
    print(f"\nReturn Statistics (horizon={horizon} candles):")
    print(f"Mean: {np.mean(returns)*100:.4f}%")
    print(f"Std: {np.std(returns)*100:.4f}%")
    print(f"Min: {np.min(returns)*100:.4f}%")
    print(f"Max: {np.max(returns)*100:.4f}%")
    
    # Percentiles
    percentiles = [1, 5, 10, 25, 33, 50, 67, 75, 90, 95, 99]
    print(f"\nPercentiles:")
    for p in percentiles:
        val = np.percentile(np.abs(returns), p)
        print(f"  {p:3d}%: {val*100:.4f}%")
    
    return returns

def test_thresholds(returns, thresholds):
    """Test different threshold configurations."""
    print(f"\n{'='*80}")
    print("TESTING THRESHOLD CONFIGURATIONS")
    print(f"{'='*80}")
    
    results = []
    
    for threshold in thresholds:
        # Binary classification
        binary_labels = [1 if r > 0 else 0 for r in returns]
        binary_counts = Counter(binary_labels)
        
        # Ternary classification
        ternary_labels = []
        for r in returns:
            if r > threshold:
                ternary_labels.append(2)  # up
            elif r < -threshold:
                ternary_labels.append(0)  # down
            else:
                ternary_labels.append(1)  # neutral
        ternary_counts = Counter(ternary_labels)
        
        # Multi-class (4 classes) - using threshold as strong, threshold*0.5 as weak
        strong_thresh = threshold
        weak_thresh = threshold * 0.5
        multi_labels = []
        for r in returns:
            if r > strong_thresh:
                multi_labels.append(3)  # strong up
            elif r > weak_thresh:
                multi_labels.append(2)  # weak up
            elif r < -strong_thresh:
                multi_labels.append(0)  # strong down
            elif r < -weak_thresh:
                multi_labels.append(1)  # weak down
            else:
                # Map neutral to weak up/down based on sign
                multi_labels.append(2 if r >= 0 else 1)
        multi_counts = Counter(multi_labels)
        
        result = {
            'threshold': threshold,
            'threshold_pct': threshold * 100,
            'binary': binary_counts,
            'ternary': ternary_counts,
            'multi_class': multi_counts
        }
        results.append(result)
        
        print(f"\nThreshold: {threshold:.6f} ({threshold*100:.4f}%)")
        print(f"  Binary:      DOWN={binary_counts[0]:6d} ({binary_counts[0]/len(returns)*100:.1f}%), "
              f"UP={binary_counts[1]:6d} ({binary_counts[1]/len(returns)*100:.1f}%)")
        
        print(f"  Ternary:     DOWN={ternary_counts[0]:6d} ({ternary_counts[0]/len(returns)*100:.1f}%), "
              f"NEUTRAL={ternary_counts[1]:6d} ({ternary_counts[1]/len(returns)*100:.1f}%), "
              f"UP={ternary_counts[2]:6d} ({ternary_counts[2]/len(returns)*100:.1f}%)")
        
        print(f"  Multi-class: S_DOWN={multi_counts[0]:6d} ({multi_counts[0]/len(returns)*100:.1f}%), "
              f"W_DOWN={multi_counts[1]:6d} ({multi_counts[1]/len(returns)*100:.1f}%), "
              f"W_UP={multi_counts[2]:6d} ({multi_counts[2]/len(returns)*100:.1f}%), "
              f"S_UP={multi_counts[3]:6d} ({multi_counts[3]/len(returns)*100:.1f}%)")
        
        # Calculate balance metrics
        ternary_balance = min(ternary_counts.values()) / max(ternary_counts.values())
        multi_balance = min(multi_counts.values()) / max(multi_counts.values())
        
        print(f"  Balance:     Ternary={ternary_balance:.3f}, Multi={multi_balance:.3f}")
    
    return results

def recommend_thresholds(returns):
    """Recommend optimal thresholds based on data distribution."""
    print(f"\n{'='*80}")
    print("RECOMMENDED THRESHOLDS")
    print(f"{'='*80}")
    
    abs_returns = np.abs(returns)
    
    # For ternary: aim for ~33% in each class
    # Neutral should capture the middle 33% of movements
    ternary_threshold = np.percentile(abs_returns, 33)
    
    # For multi-class: aim for more balanced distribution
    # Strong movements: top/bottom 20%
    # Weak movements: next 30% each
    strong_threshold = np.percentile(abs_returns, 60)
    weak_threshold = np.percentile(abs_returns, 20)
    
    print(f"\nRecommended for TERNARY classification:")
    print(f"  direction_threshold: {ternary_threshold:.6f} ({ternary_threshold*100:.4f}%)")
    
    print(f"\nRecommended for MULTI_CLASS classification:")
    print(f"  strong_direction_threshold: {strong_threshold:.6f} ({strong_threshold*100:.4f}%)")
    print(f"  weak_direction_threshold: {weak_threshold:.6f} ({weak_threshold*100:.4f}%)")
    
    return {
        'ternary_threshold': ternary_threshold,
        'strong_threshold': strong_threshold,
        'weak_threshold': weak_threshold
    }

def main():
    # Load config
    with open('config_1years_gpu.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    csv_file = config['data']['training_file']
    horizon = config['data']['forecast_horizon']
    
    # Analyze price movements
    returns = analyze_price_movements(csv_file, horizon)
    
    # Test different thresholds
    test_thresholds_list = [
        0.0001,  # 0.01%
        0.0002,  # 0.02%
        0.0004,  # 0.04% (current)
        0.0008,  # 0.08%
        0.0010,  # 0.10%
        0.0015,  # 0.15%
        0.0020,  # 0.20%
        0.0025,  # 0.25%
        0.0030,  # 0.30%
    ]
    
    test_thresholds(returns, test_thresholds_list)
    
    # Recommend optimal thresholds
    recommended = recommend_thresholds(returns)
    
    # Test recommended thresholds
    print(f"\n{'='*80}")
    print("TESTING RECOMMENDED THRESHOLDS")
    print(f"{'='*80}")
    test_thresholds(returns, [recommended['ternary_threshold']])

if __name__ == "__main__":
    main()
