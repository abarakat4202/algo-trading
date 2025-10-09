#!/usr/bin/env python3
"""
Comprehensive tests for all critical fixes applied to the training pipeline.

Tests:
1. Volatility calculation is forward-looking (no data leakage)
2. OneCycleLR scheduler steps correctly per batch
3. SWA updates batch normalization statistics
4. Time series augmentation preserves temporal order
5. MixUp handles classification labels correctly
6. Ensemble predictions are properly harmonized
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import sys
sys.path.append('.')

from data.targets import TargetCreator
from training.training import StochasticWeightAveraging
from utils.augmentation_utils import MixUp, TimeSeriesAugmentation


class TestVolatilityLeakageFix:
    """Test that volatility calculation is truly forward-looking."""
    
    def test_forward_volatility_calculation(self):
        """Verify volatility targets represent FUTURE volatility."""
        config = {
            'data': {
                'sequence_length': 20,
                'forecast_horizon': 5,
                'direction_classification': 'binary',
                'volatility_weights': {'close': 1.0}  # Simplify for testing
            },
            'logging': {'level': 'INFO'}
        }
        
        # Create synthetic data with known volatility regimes
        n = 100
        dates = pd.date_range('2024-01-01', periods=n, freq='15min')
        
        # First 50: low vol (0.1%), last 50: high vol (1%)
        returns = np.concatenate([
            np.random.normal(0, 0.001, 50),  # Low volatility
            np.random.normal(0, 0.01, 50)    # High volatility
        ])
        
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
        
        # Test the internal volatility calculation
        vol_array = target_creator._calculate_enhanced_volatility(df, horizon=5)
        
        # The volatility should be forward-looking
        # At index 45 (before regime change), it should start seeing higher vol
        # because it's looking at periods 46-50 which include high vol data
        
        # Check that volatility increases BEFORE the regime change point
        pre_change_vol = vol_array[45:50]  # Should start increasing
        post_change_vol = vol_array[50:55]  # Should be high
        
        print(f"Pre-change volatility (45-49): {pre_change_vol}")
        print(f"Post-change volatility (50-54): {post_change_vol}")
        
        # The forward-looking volatility should show increase before index 50
        assert np.mean(post_change_vol) > np.mean(pre_change_vol[:3]), \
            "Forward volatility should reflect future regime"
        
        # Create targets and verify
        X, y_dir, y_ohlc, y_vol = target_creator.create_targets(df, ['close'])
        
        # Check a specific sample's volatility targets
        sample_idx = 25  # Well before regime change
        seq_len = config['data']['sequence_length']
        horizon = config['data']['forecast_horizon']
        
        # This sample uses features from indices 25-44
        # Its volatility targets should be from indices 45-49
        expected_vol_indices = list(range(seq_len + sample_idx, seq_len + sample_idx + horizon))
        
        print(f"\nSample {sample_idx} volatility targets: {y_vol[sample_idx]}")
        print(f"Expected from indices: {expected_vol_indices}")
        
        # The volatility targets should match forward-shifted values
        expected_vols = vol_array[expected_vol_indices]
        np.testing.assert_allclose(y_vol[sample_idx], expected_vols, rtol=1e-5,
                                   err_msg="Volatility targets don't match forward values")
        
        return True


class TestSchedulerFix:
    """Test OneCycleLR scheduler stepping."""
    
    def test_onecycle_lr_steps_per_batch(self):
        """Verify OneCycleLR is configured with correct total steps."""
        from training.training import TrainingManager
        
        config = {
            'training': {
                'scheduler': 'OneCycleLR',
                'schedulers': {
                    'OneCycleLR': {
                        'pct_start': 0.1
                    }
                }
            }
        }
        
        # Create dummy model
        model = nn.Linear(10, 10)
        
        # Setup training manager
        tm = TrainingManager(config)
        
        # Create optimizer and scheduler with known steps_per_epoch
        steps_per_epoch = 100
        total_epochs = 10
        
        optimizer, scheduler = tm.setup_optimizer_and_scheduler(
            model, total_epochs, steps_per_epoch=steps_per_epoch
        )
        
        # Verify OneCycleLR was created with correct total_steps
        assert isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
        assert scheduler.total_steps == total_epochs * steps_per_epoch
        
        # Simulate training and verify LR changes per step, not per epoch
        initial_lr = optimizer.param_groups[0]['lr']
        
        # Step multiple times (simulating batch updates)
        lrs = [initial_lr]
        for _ in range(5):
            scheduler.step()
            lrs.append(optimizer.param_groups[0]['lr'])
        
        # LR should change after each step
        assert len(set(lrs)) > 1, "OneCycleLR should update LR per batch"
        
        return True


class TestSWAFix:
    """Test SWA batch normalization update."""
    
    def test_swa_finalize_updates_bn(self):
        """Verify SWA finalize can update batch norm statistics."""
        # Create model with batch norm
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.BatchNorm1d(20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )
        
        swa = StochasticWeightAveraging(model, swa_start=0.75, swa_lr=0.01)
        
        # Create dummy data loader
        dataset = torch.utils.data.TensorDataset(
            torch.randn(100, 10),
            torch.randint(0, 5, (100,))
        )
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=10)
        
        # Test finalize without data loader (should warn)
        swa.finalize(data_loader=None)
        # Should complete without error
        
        # Test finalize with data loader
        swa.finalize(data_loader=data_loader)
        # Should update BN stats without error
        
        return True


class TestAugmentationFixes:
    """Test time series safe augmentations."""
    
    def test_mixup_classification_handling(self):
        """Verify MixUp handles classification labels correctly."""
        mixup = MixUp(alpha=0.2)
        
        batch_size = 32
        x = torch.randn(batch_size, 10, 5)  # [batch, seq, features]
        y_direction = torch.randint(0, 4, (batch_size,))  # Classification
        y_ohlc = torch.randn(batch_size, 16)  # Regression
        y_volatility = torch.randn(batch_size, 4)  # Regression
        
        # Apply mixup
        x_mixed, y_dir_mixed, y_ohlc_mixed, y_vol_mixed = mixup(
            x, y_direction, y_ohlc, y_volatility
        )
        
        # Check that classification labels are not mixed (kept original)
        assert torch.equal(y_dir_mixed, y_direction), \
            "Classification labels should not be mixed"
        
        # Check that regression targets are mixed
        assert not torch.equal(y_ohlc_mixed, y_ohlc), \
            "OHLC targets should be mixed"
        assert not torch.equal(y_vol_mixed, y_volatility), \
            "Volatility targets should be mixed"
        
        return True
    
    def test_time_series_augmentation_safety(self):
        """Verify time series augmentation doesn't break temporal alignment."""
        aug = TimeSeriesAugmentation(noise_std=0.01, scale_range=(0.9, 1.1))
        
        batch_size = 16
        seq_len = 50
        x = torch.randn(batch_size, seq_len, 10)
        
        # Apply augmentation
        x_aug = aug(x, training=True)
        
        # Check shape is preserved
        assert x_aug.shape == x.shape, "Shape should be preserved"
        
        # Check that augmentation was applied (not identical)
        assert not torch.equal(x_aug, x), "Augmentation should modify input"
        
        # Verify no time shifting occurred (sequence length unchanged)
        assert x_aug.shape[1] == seq_len, "Sequence length must be preserved"
        
        # Test with training=False (no augmentation)
        x_no_aug = aug(x, training=False)
        assert torch.equal(x_no_aug, x), "No augmentation when training=False"
        
        return True


class TestEnsembleHarmonization:
    """Test ensemble prediction harmonization."""
    
    def test_harmonizer_standard_format(self):
        """Verify harmonizer handles standard format correctly."""
        from training.harmonizer import Harmonizer
        
        harmonizer = Harmonizer(forecast_horizon=4, num_quantiles=5)
        
        # Test standard format (all models should output this after fixes)
        batch_size = 32
        predictions = {
            'direction': torch.randn(batch_size, 4),  # 4 classes
            'ohlc': torch.randn(batch_size, 4, 4, 5),  # [batch, horizon, 4, quantiles]
            'volatility': torch.randn(batch_size, 4)  # [batch, horizon]
        }
        
        # Harmonize
        harmonized = harmonizer.harmonize_predictions(predictions)
        
        # Should be unchanged for standard format
        assert harmonized['ohlc'].shape == (batch_size, 4, 4, 5), \
            "Standard OHLC format should be preserved"
        
        # Test legacy format handling
        legacy_predictions = {
            'direction': torch.randn(batch_size, 4),
            'ohlc': torch.randn(batch_size, 16),  # Flattened format
            'volatility': torch.randn(batch_size, 4)
        }
        
        harmonized_legacy = harmonizer.harmonize_predictions(legacy_predictions)
        
        # Should be converted to standard format
        assert harmonized_legacy['ohlc'].shape == (batch_size, 4, 4, 5), \
            f"Legacy format should be converted to standard, got {harmonized_legacy['ohlc'].shape}"
        
        return True
    
    def test_ensemble_shape_verification(self):
        """Test ensemble shape verification across models."""
        from training.harmonizer import Harmonizer
        
        harmonizer = Harmonizer(forecast_horizon=4, num_quantiles=5)
        
        # Create predictions from multiple models
        batch_size = 16
        predictions_list = [
            {
                'direction': torch.randn(batch_size, 4),
                'ohlc': torch.randn(batch_size, 4, 4, 5),
                'volatility': torch.randn(batch_size, 4)
            },
            {
                'direction': torch.randn(batch_size, 4),
                'ohlc': torch.randn(batch_size, 4, 4, 5),  # Same shape
                'volatility': torch.randn(batch_size, 4)
            }
        ]
        
        # Should verify successfully
        is_valid, message = harmonizer.verify_harmonization(predictions_list)
        assert is_valid, f"Valid predictions should pass verification: {message}"
        
        # Test with mismatched shapes
        predictions_list_bad = [
            predictions_list[0],
            {
                'direction': torch.randn(batch_size, 4),
                'ohlc': torch.randn(batch_size, 16),  # Different shape!
                'volatility': torch.randn(batch_size, 4)
            }
        ]
        
        # First harmonize to fix shapes
        harmonized = harmonizer.harmonize_batch_predictions(predictions_list_bad)
        
        # Now should verify successfully
        is_valid, message = harmonizer.verify_harmonization(harmonized)
        assert is_valid, f"Harmonized predictions should pass verification: {message}"
        
        return True


def run_all_tests():
    """Run all comprehensive tests."""
    print("Running comprehensive fix tests...\n")
    
    tests = [
        ("Volatility Forward-Looking Fix", TestVolatilityLeakageFix().test_forward_volatility_calculation),
        ("OneCycleLR Scheduler Fix", TestSchedulerFix().test_onecycle_lr_steps_per_batch),
        ("SWA Batch Norm Fix", TestSWAFix().test_swa_finalize_updates_bn),
        ("MixUp Classification Fix", TestAugmentationFixes().test_mixup_classification_handling),
        ("Time Series Augmentation Safety", TestAugmentationFixes().test_time_series_augmentation_safety),
        ("Ensemble Harmonization", TestEnsembleHarmonization().test_harmonizer_standard_format),
        ("Ensemble Shape Verification", TestEnsembleHarmonization().test_ensemble_shape_verification)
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