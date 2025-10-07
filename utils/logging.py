"""
Logging utilities for the trading system.
"""
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import json
import pandas as pd
import numpy as np


def setup_logging(config: Dict[str, Any], name: str = 'trading_system') -> logging.Logger:
    """Setup logging configuration."""
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.get('level', 'INFO')))

    # Clear existing handlers
    logger.handlers.clear()

    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_formatter = logging.Formatter(
        '%(levelname)s - %(name)s - %(message)s'
    )

    # File handler
    log_file = config.get('log_file')
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10*1024*1024, backupCount=5
    )
    file_handler.setLevel(getattr(logging, config['level']))
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    return logger


class MetricsLogger:
    """Log training and evaluation metrics."""

    def __init__(self, log_dir: str = 'logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.metrics_file = self.log_dir / 'metrics.jsonl'

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log metrics to file."""
        log_entry = {
            'step': step,
            'timestamp': pd.Timestamp.now().isoformat(),
            **metrics
        }

        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

    def log_training_metrics(self, epoch: int, train_metrics: Dict[str, float],
                           val_metrics: Dict[str, float]) -> None:
        """Log training metrics."""
        metrics = {
            'epoch': epoch,
            'phase': 'train',
            **train_metrics
        }
        self.log_metrics(metrics, epoch)

        metrics = {
            'epoch': epoch,
            'phase': 'val',
            **val_metrics
        }
        self.log_metrics(metrics, epoch)

    def log_prediction_metrics(self, predictions: Dict[str, Any], targets: Dict[str, Any]) -> None:
        """Log prediction performance metrics."""
        metrics = {
            'phase': 'prediction',
            'direction_accuracy': np.mean(predictions['direction'] == targets['direction']),
            'ohlc_mae': np.mean(np.abs(predictions['ohlc'] - targets['ohlc'])),
            'volatility_mae': np.mean(np.abs(predictions['volatility'] - targets['volatility']))
        }
        self.log_metrics(metrics)


class PerformanceTracker:
    """Track system performance metrics."""

    def __init__(self, log_dir: str = 'logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.performance_file = self.log_dir / 'performance.json'

        self.start_time = None
        self.metrics = {
            'data_loading_time': 0.0,
            'feature_engineering_time': 0.0,
            'training_time': 0.0,
            'inference_time': 0.0,
            'prediction_time': 0.0,  # Added prediction_time
            'total_predictions': 0,
            'successful_predictions': 0
        }

    def start_timer(self) -> None:
        """Start performance tracking."""
        import time
        self.start_time = time.time()

    def end_timer(self, operation: str) -> float:
        """End timer and record duration."""
        import time
        if self.start_time is None:
            return 0.0

        duration = time.time() - self.start_time
        self.metrics[f'{operation}_time'] += duration
        self.start_time = None
        return duration

    def record_prediction(self, success: bool = True) -> None:
        """Record prediction attempt."""
        self.metrics['total_predictions'] += 1
        if success:
            self.metrics['successful_predictions'] += 1

    def save_performance_report(self) -> None:
        """Save performance report to file."""
        accuracy = (self.metrics['successful_predictions'] / max(self.metrics['total_predictions'], 1))

        report = {
            'summary': {
                'total_predictions': self.metrics['total_predictions'],
                'successful_predictions': self.metrics['successful_predictions'],
                'accuracy': accuracy
            },
            'timing': {
                'data_loading': self.metrics['data_loading_time'],
                'feature_engineering': self.metrics['feature_engineering_time'],
                'training': self.metrics['training_time'],
                'inference': self.metrics['inference_time'],
                'prediction': self.metrics['prediction_time']
            }
        }

        with open(self.performance_file, 'w') as f:
            json.dump(report, f, indent=2)

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary."""
        accuracy = (self.metrics['successful_predictions'] / max(self.metrics['total_predictions'], 1))

        return {
            'total_predictions': self.metrics['total_predictions'],
            'successful_predictions': self.metrics['successful_predictions'],
            'accuracy': accuracy,
            'avg_inference_time': self.metrics['inference_time'] / max(self.metrics['total_predictions'], 1)
        }
