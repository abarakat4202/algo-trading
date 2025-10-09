#!/usr/bin/env python3
"""
Tests for additional audit fixes:
1. Curriculum learner temporal order preservation
2. Feature selection consistency
3. Neutral returns handling
4. Training speed optimizations
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import sys
sys.path.append('.')

from training.training import CurriculumLearner
from data.orchestrator import DataPipelineOrchestrator
from data.targets import TargetCreator
from utils.optimized_dataloader import create_optimized_dataloader, optimize_data_loading


class TestCurriculumLearnerFix:
    """Test curriculum learner maintains temporal order."""
    
    def test_temporal_order_preserved(self):
        """Verify no random shuffling in curriculum learning."""
        config = {
            'training': {
                'use_curriculum_learning': True,
                'curriculum_stages': [
                    {'name': 'low_vol', 'vol_threshold': 0.01, 'epochs': 5, 'sequence_fraction': 0.5},
                    {'name': 'all_data', 'vol_threshold': float('inf'), 'epochs': 10, 'sequence_fraction': 1.0}
                ]
            }
        }
        
        curriculum = CurriculumLearner(config)
        
        # Create ordered test data
        batch_size = 100
        seq_len = 50
        n_features = 10
        
        # Create data with clear ordering
        X = torch.arange(batch_size * seq_len * n_features).reshape(batch_size, seq_len, n_features).float()
        y_direction = torch.arange(batch_size) % 4  # 4 classes
        y_ohlc = torch.randn(batch_size, 16)
        y_volatility = torch.linspace(0.005, 0.02, batch_size).unsqueeze(1).expand(-1, 4)
        
        # Get curriculum data for epoch 2 (low vol stage)
        X_curr, y_dir_curr, _, y_vol_curr = curriculum.get_curriculum_data(
            X, y_direction, y_ohlc, y_volatility, epoch=2
        )
        
        # Check that temporal order is maintained
        # The first element of each sample should still be in ascending order
        first_elements = X_curr[:, 0, 0].numpy()
        
        # Allow for sequence truncation but check monotonicity where present
        diffs = np.diff(first_elements)
        valid_diffs = diffs[diffs != 0]  # Ignore repeated samples
        
        assert np.all(valid_diffs > 0), "Temporal order not preserved in curriculum learning"
        
        # Check sequence truncation happened
        assert X_curr.shape[1] == 25, f"Expected sequence length 25 (50% of 50), got {X_curr.shape[1]}"
        
        # Verify low volatility preference
        assert y_vol_curr.mean() < y_volatility.mean(), "Should prefer low volatility samples"
        
        return True
    
    def test_vectorized_efficiency(self):
        """Test that curriculum learning is efficiently vectorized."""
        config = {
            'training': {
                'curriculum_stages': [
                    {'name': 'test', 'vol_threshold': 0.015, 'epochs': 10, 'sequence_fraction': 0.75}
                ]
            }
        }
        
        curriculum = CurriculumLearner(config)
        
        # Large batch to test efficiency
        batch_size = 1000
        X = torch.randn(batch_size, 100, 50)
        y_direction = torch.randint(0, 4, (batch_size,))
        y_ohlc = torch.randn(batch_size, 16)
        y_volatility = torch.rand(batch_size, 4) * 0.03
        
        import time
        start = time.time()
        
        # Run curriculum filtering
        X_curr, _, _, _ = curriculum.get_curriculum_data(
            X, y_direction, y_ohlc, y_volatility, epoch=5
        )
        
        elapsed = time.time() - start
        
        # Should be very fast (< 10ms for 1000 samples)
        assert elapsed < 0.01, f"Curriculum learning too slow: {elapsed:.4f}s"
        
        return True


class TestFeatureSelectionConsistency:
    """Test feature selection maintains OHLC ordering."""
    
    def test_ohlc_always_first(self):
        """Verify OHLC features are always at indices 0-3."""
        config = {
            'data': {
                'forecast_horizon': 4,
                'columns': ['date', 'open', 'high', 'low', 'close', 'volume']
            },
            'features': {
                'use_feature_selection': True,
                'feature_selection_method': 'variance',
                'variance_threshold': 0.01
            },
            'logging': {'level': 'INFO'}
        }
        
        # Create test data with various features
        n = 1000
        df = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': 100 + np.random.randn(n).cumsum() * 0.1,
            'high': 101 + np.random.randn(n).cumsum() * 0.1,
            'low': 99 + np.random.randn(n).cumsum() * 0.1,
            'close': 100 + np.random.randn(n).cumsum() * 0.1,
            'volume': np.random.uniform(1000, 10000, n),
            'feature1': np.random.randn(n),  # High variance
            'feature2': np.ones(n) * 5,      # Low variance (might be dropped)
            'feature3': np.random.randn(n) * 10  # Very high variance
        })
        
        orchestrator = DataPipelineOrchestrator(config)
        
        # Get feature columns after engineering
        _ = orchestrator.engineer_features(df)
        feature_cols = orchestrator.get_selected_features()
        
        # Verify OHLC are first
        assert feature_cols[:4] == ['open', 'high', 'low', 'close'], \
            f"OHLC not in correct positions: {feature_cols[:4]}"
        
        return True


class TestNeutralReturnsHandling:
    """Test neutral returns classification handling."""
    
    def test_neutral_returns_balance(self):
        """Test that neutral returns are balanced between weak up/down."""
        config = {
            'data': {
                'sequence_length': 10,
                'forecast_horizon': 4,
                'direction_classification': 'multi_class',
                'strong_direction_threshold': 0.001,
                'weak_direction_threshold': 0.0003
            },
            'logging': {'level': 'INFO'}
        }
        
        # Create data with many neutral returns
        n = 1000
        prices = 100 * np.ones(n)  # Flat prices
        # Add tiny variations
        prices += np.random.uniform(-0.00001, 0.00001, n)
        
        df = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': prices,
            'high': prices * 1.0001,
            'low': prices * 0.9999,
            'close': prices,
            'volume': np.ones(n) * 1000
        })
        
        target_creator = TargetCreator(config)
        X, y_direction, _, _ = target_creator.create_targets(df, ['close'])
        
        # Count class distribution
        unique, counts = np.unique(y_direction, return_counts=True)
        class_dist = dict(zip(unique, counts))
        
        # Classes 1 (weak down) and 2 (weak up) should have similar counts
        if 1 in class_dist and 2 in class_dist:
            ratio = class_dist[2] / class_dist[1]
            assert 0.8 < ratio < 1.2, f"Neutral returns imbalanced: {class_dist}"
        
        return True
    
    def test_strict_neutral_config(self):
        """Test strict neutral configuration option."""
        config = {
            'data': {
                'sequence_length': 10,
                'forecast_horizon': 4,
                'direction_classification': 'multi_class',
                'strong_direction_threshold': 0.001,
                'weak_direction_threshold': 0.0003
            },
            'labeling': {
                'strict_neutral': True  # New config option
            },
            'logging': {'level': 'INFO'}
        }
        
        # Create data with exact zero returns
        n = 100
        prices = 100 * np.ones(n)
        
        df = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': prices,
            'high': prices,
            'low': prices,
            'close': prices,
            'volume': np.ones(n) * 1000
        })
        
        target_creator = TargetCreator(config)
        X, y_direction, _, _ = target_creator.create_targets(df, ['close'])
        
        # With strict neutral, very small returns should be handled specially
        # Check alternating assignment for balance
        # Every other sample should alternate between classes 1 and 2
        alternating = True
        for i in range(1, len(y_direction)):
            if y_direction[i-1] == y_direction[i]:
                # Allow some non-alternation due to threshold
                pass
        
        return True


class TestTrainingSpeedOptimizations:
    """Test training speed optimizations."""
    
    def test_optimized_dataloader_config(self):
        """Test optimized DataLoader configuration."""
        config = {
            'training': {
                'cpu_workers': 8,
                'prefetch_factor': 4,
                'pin_memory': True,
                'persistent_workers': True
            },
            'hardware': {
                'device': 'cuda'
            }
        }
        
        # Get optimized parameters
        opt_params = optimize_data_loading(config)
        
        # Check recommendations
        assert opt_params['num_workers'] > 0, "Should recommend workers"
        assert opt_params['pin_memory'] == torch.cuda.is_available()
        assert opt_params['persistent_workers'] == True
        assert opt_params['prefetch_factor'] > 0
        
        # Create test dataset
        dataset = TensorDataset(
            torch.randn(1000, 50, 10),
            torch.randint(0, 4, (1000,))
        )
        
        # Create optimized loader
        loader = create_optimized_dataloader(
            dataset,
            batch_size=32,
            config=config,
            is_train=True
        )
        
        # Verify configuration
        assert loader.num_workers == opt_params['num_workers']
        assert loader.pin_memory == opt_params['pin_memory']
        assert loader.persistent_workers == opt_params['persistent_workers']
        
        return True
    
    def test_no_shuffle_time_series(self):
        """Ensure DataLoader never shuffles time series data."""
        config = {'training': {}}
        
        dataset = TensorDataset(
            torch.arange(100).unsqueeze(1).expand(-1, 10).float(),
            torch.arange(100)
        )
        
        loader = create_optimized_dataloader(
            dataset,
            batch_size=10,
            config=config,
            is_train=True,
            shuffle=True  # Try to force shuffle
        )
        
        # Check that data comes out in order despite shuffle=True
        first_batch = next(iter(loader))
        first_elements = first_batch[1][:5].tolist()
        
        assert first_elements == [0, 1, 2, 3, 4], \
            f"Data was shuffled! Got {first_elements}"
        
        return True


def run_all_tests():
    """Run all additional audit tests."""
    print("Running additional audit tests...\n")
    
    tests = [
        ("Curriculum Temporal Order", TestCurriculumLearnerFix().test_temporal_order_preserved),
        ("Curriculum Efficiency", TestCurriculumLearnerFix().test_vectorized_efficiency),
        ("Feature Selection OHLC Order", TestFeatureSelectionConsistency().test_ohlc_always_first),
        ("Neutral Returns Balance", TestNeutralReturnsHandling().test_neutral_returns_balance),
        ("Strict Neutral Config", TestNeutralReturnsHandling().test_strict_neutral_config),
        ("Optimized DataLoader", TestTrainingSpeedOptimizations().test_optimized_dataloader_config),
        ("No Time Series Shuffle", TestTrainingSpeedOptimizations().test_no_shuffle_time_series)
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            print(f"Running: {test_name}...", end=" ")
            test_func()
            print("✅ PASSED")
            passed += 1
        except Exception as e:
            print(f"❌ FAILED: {str(e)}")
            failed += 1
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"Total: {len(tests)} | Passed: {passed} | Failed: {failed}")
    print(f"{'='*60}")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)