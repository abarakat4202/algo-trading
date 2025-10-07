"""
Helper utilities for the trading system.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import os
from pathlib import Path


class DataUtils:
    """Data manipulation utilities."""

    @staticmethod
    def save_predictions(predictions: Dict[str, np.ndarray], output_path: str) -> None:
        """Save predictions to JSON file."""
        Path(output_path).parent.mkdir(exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        serializable_preds = {}
        for key, value in predictions.items():
            if isinstance(value, np.ndarray):
                serializable_preds[key] = value.tolist()
            else:
                serializable_preds[key] = value

        import json
        with open(output_path, 'w') as f:
            json.dump(serializable_preds, f, indent=2)

    @staticmethod
    def load_predictions(input_path: str) -> Dict[str, np.ndarray]:
        """Load predictions from JSON file."""
        import json
        with open(input_path, 'r') as f:
            data = json.load(f)

        # Convert lists back to numpy arrays
        predictions = {}
        for key, value in data.items():
            if isinstance(value, list):
                predictions[key] = np.array(value)
            else:
                predictions[key] = value

        return predictions

    @staticmethod
    def calculate_metrics(predictions: Dict[str, np.ndarray], targets: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate prediction metrics."""
        metrics = {}

        # Direction accuracy
        if 'direction' in predictions and 'direction' in targets:
            direction_acc = np.mean(predictions['direction'] == targets['direction'])
            metrics['direction_accuracy'] = direction_acc

        # OHLC MAE
        if 'ohlc' in predictions and 'ohlc' in targets:
            ohlc_mae = np.mean(np.abs(predictions['ohlc'] - targets['ohlc']))
            metrics['ohlc_mae'] = ohlc_mae

        # Volatility MAE
        if 'volatility' in predictions and 'volatility' in targets:
            volatility_mae = np.mean(np.abs(predictions['volatility'] - targets['volatility']))
            metrics['volatility_mae'] = volatility_mae

        return metrics


class ModelUtils:
    """Model utilities."""

    @staticmethod
    def count_parameters(model) -> int:
        """Count total parameters in a model."""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @staticmethod
    def save_checkpoint(model, optimizer, epoch: int, loss: float, checkpoint_path: str) -> None:
        """Save model checkpoint."""
        Path(checkpoint_path).parent.mkdir(exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss
        }

        import torch
        torch.save(checkpoint, checkpoint_path)

    @staticmethod
    def load_checkpoint(checkpoint_path: str, model, optimizer=None):
        """Load model checkpoint."""
        import torch
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        return checkpoint.get('epoch', 0), checkpoint.get('loss', float('inf'))


class ValidationUtils:
    """Data validation utilities."""

    @staticmethod
    def validate_config(config: Dict[str, Any]) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []

        # Check required sections
        required_sections = ['data', 'model', 'training', 'features']
        for section in required_sections:
            if section not in config:
                errors.append(f"Missing required section: {section}")

        # Validate data config
        if 'data' in config:
            data_config = config['data']
            if data_config.get('sequence_length', 0) <= 0:
                errors.append("sequence_length must be positive")
            if data_config.get('forecast_horizon', 0) <= 0:
                errors.append("forecast_horizon must be positive")

        # Validate model config
        if 'model' in config:
            model_config = config['model']
            if model_config.get('batch_size', 0) <= 0:
                errors.append("batch_size must be positive")
            if model_config.get('epochs', 0) <= 0:
                errors.append("epochs must be positive")

        return errors

    @staticmethod
    def validate_ohlcv_data(df: pd.DataFrame) -> List[str]:
        """Validate OHLCV data and return list of warnings/errors."""
        issues = []

        # Check for required columns
        required_cols = ['open', 'high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")

        # Check for negative prices
        for col in required_cols:
            if col in df.columns:
                negative_values = (df[col] <= 0).sum()
                if negative_values > 0:
                    issues.append(f"Found {negative_values} non-positive values in {col}")

        # Check OHLC relationships
        if all(col in df.columns for col in required_cols):
            invalid_ohlc = (
                (df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close'])
            )
            if invalid_ohlc.any():
                issues.append(f"Found {invalid_ohlc.sum()} invalid OHLC relationships")

        return issues


class FileUtils:
    """File and path utilities."""

    @staticmethod
    def ensure_directory(path: str) -> None:
        """Ensure directory exists."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
        """Get the latest checkpoint file."""
        if not os.path.exists(checkpoint_dir):
            return None

        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
        if not checkpoints:
            return None

        checkpoints.sort()
        return os.path.join(checkpoint_dir, checkpoints[-1])

    @staticmethod
    def cleanup_old_files(directory: str, keep_last: int = 5) -> None:
        """Clean up old files, keeping only the most recent ones."""
        if not os.path.exists(directory):
            return

        files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
        files.sort()

        # Remove old files
        for file in files[:-keep_last]:
            os.remove(os.path.join(directory, file))


class MetricsUtils:
    """Metrics calculation utilities."""

    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio."""
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0.0

    @staticmethod
    def calculate_max_drawdown(values: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        if len(values) < 2:
            return 0.0

        peak = values[0]
        max_dd = 0.0

        for value in values[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            max_dd = max(max_dd, dd)

        return max_dd

    @staticmethod
    def calculate_direction_accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
        """Calculate direction prediction accuracy."""
        return np.mean(predictions == targets)

    @staticmethod
    def calculate_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
        """Calculate Mean Absolute Error."""
        return np.mean(np.abs(predictions - targets))

def dd(*args):
    """Simulate Laravel's dd() in Python."""
    for arg in args:
        pprint.pprint(arg)  # pretty print each argument
    sys.exit(0)  # terminate execution