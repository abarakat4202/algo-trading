"""
Walk-Forward Validation for Time Series.

Implements proper walk-forward validation to prevent data leakage in time series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Generator, Tuple, Dict, Any, Optional
import logging
from dataclasses import dataclass


@dataclass
class WalkForwardWindow:
    """Represents a single walk-forward validation window."""
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    window_id: int
    
    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start
    
    @property
    def val_size(self) -> int:
        return self.val_end - self.val_start
    
    @property 
    def test_size(self) -> int:
        return self.test_end - self.test_start


class WalkForwardValidator:
    """
    Walk-Forward Validation for time series with proper gap handling.
    
    Key Features:
    - Expanding or sliding windows
    - Gap between train/val/test to prevent leakage
    - Minimum training size enforcement
    - Proper handling of multi-step forecasts
    """
    
    def __init__(self, 
                 n_samples: int,
                 n_windows: int = 5,
                 train_ratio: float = 0.6,
                 val_ratio: float = 0.2,
                 test_ratio: float = 0.2,
                 gap_size: int = 96,  # 1 day for 15-min bars
                 min_train_size: int = 1000,
                 expanding_window: bool = True,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize walk-forward validator.
        
        Args:
            n_samples: Total number of samples
            n_windows: Number of walk-forward windows
            train_ratio: Ratio of window for training
            val_ratio: Ratio of window for validation
            test_ratio: Ratio of window for testing
            gap_size: Number of samples gap between splits
            min_train_size: Minimum training samples required
            expanding_window: If True, training window expands; else slides
            logger: Optional logger
        """
        self.n_samples = n_samples
        self.n_windows = n_windows
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.gap_size = gap_size
        self.min_train_size = min_train_size
        self.expanding_window = expanding_window
        self.logger = logger or logging.getLogger(__name__)
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        # Calculate window parameters
        self._calculate_windows()
    
    def _calculate_windows(self):
        """Calculate window positions."""
        # Reserve initial data for minimum training
        initial_train_size = max(self.min_train_size, int(self.n_samples * 0.2))
        
        # Calculate step size for windows
        remaining_samples = self.n_samples - initial_train_size
        window_step = remaining_samples // (self.n_windows + 1)
        
        if window_step < self.gap_size * 3:
            self.logger.warning(f"Window step ({window_step}) is small compared to gap size ({self.gap_size})")
        
        self.windows = []
        
        for i in range(self.n_windows):
            # Calculate window end position
            window_end = initial_train_size + (i + 1) * window_step
            window_end = min(window_end, self.n_samples)
            
            # Calculate window size and splits
            if self.expanding_window:
                # Expanding window: start from beginning
                train_start = 0
                available_for_window = window_end
            else:
                # Sliding window: fixed size
                window_size = initial_train_size + window_step
                train_start = max(0, window_end - window_size)
                available_for_window = window_end - train_start
            
            # Calculate split sizes
            train_size = int(available_for_window * self.train_ratio)
            val_size = int(available_for_window * self.val_ratio)
            test_size = int(available_for_window * self.test_ratio)
            
            # Ensure minimum training size
            if train_size < self.min_train_size:
                train_size = min(self.min_train_size, available_for_window - 2 * self.gap_size - 10)
                remaining = available_for_window - train_size - 2 * self.gap_size
                val_size = int(remaining * 0.5)
                test_size = remaining - val_size
            
            # Calculate positions with gaps
            train_end = train_start + train_size
            val_start = train_end + self.gap_size
            val_end = val_start + val_size
            test_start = val_end + self.gap_size
            test_end = min(test_start + test_size, self.n_samples)
            
            # Validate window
            if test_end > self.n_samples or val_start >= test_end:
                self.logger.warning(f"Window {i} extends beyond data, adjusting...")
                test_end = self.n_samples
                test_start = test_end - test_size
                val_end = test_start - self.gap_size
                val_start = val_end - val_size
            
            window = WalkForwardWindow(
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
                window_id=i
            )
            
            self.windows.append(window)
            
            self.logger.info(f"Window {i}: Train[{train_start}:{train_end}] "
                           f"Val[{val_start}:{val_end}] Test[{test_start}:{test_end}]")
    
    def get_splits(self, X: np.ndarray, y: np.ndarray) -> Generator[Tuple[np.ndarray, ...], None, None]:
        """
        Generate train/val/test splits for walk-forward validation.
        
        Args:
            X: Feature array
            y: Target array
            
        Yields:
            Tuples of (X_train, X_val, X_test, y_train, y_val, y_test, window_info)
        """
        for window in self.windows:
            # Extract splits
            X_train = X[window.train_start:window.train_end]
            X_val = X[window.val_start:window.val_end]
            X_test = X[window.test_start:window.test_end]
            
            y_train = y[window.train_start:window.train_end]
            y_val = y[window.val_start:window.val_end]
            y_test = y[window.test_start:window.test_end]
            
            # Create window info
            window_info = {
                'window_id': window.window_id,
                'train_size': len(X_train),
                'val_size': len(X_val),
                'test_size': len(X_test),
                'train_range': (window.train_start, window.train_end),
                'val_range': (window.val_start, window.val_end),
                'test_range': (window.test_start, window.test_end),
                'expanding': self.expanding_window
            }
            
            yield X_train, X_val, X_test, y_train, y_val, y_test, window_info
    
    def get_cv_indices(self) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Get train/test indices for sklearn compatibility.
        
        Yields:
            Tuples of (train_indices, test_indices)
        """
        for window in self.windows:
            # Combine train and val for training
            train_indices = np.arange(window.train_start, window.val_end)
            test_indices = np.arange(window.test_start, window.test_end)
            
            yield train_indices, test_indices
    
    def summarize(self) -> Dict[str, Any]:
        """Get summary statistics of the validation windows."""
        train_sizes = [w.train_size for w in self.windows]
        val_sizes = [w.val_size for w in self.windows]
        test_sizes = [w.test_size for w in self.windows]
        
        return {
            'n_windows': self.n_windows,
            'expanding_window': self.expanding_window,
            'gap_size': self.gap_size,
            'train_sizes': {
                'min': min(train_sizes),
                'max': max(train_sizes),
                'mean': np.mean(train_sizes)
            },
            'val_sizes': {
                'min': min(val_sizes),
                'max': max(val_sizes),
                'mean': np.mean(val_sizes)
            },
            'test_sizes': {
                'min': min(test_sizes),
                'max': max(test_sizes),
                'mean': np.mean(test_sizes)
            },
            'total_samples': self.n_samples
        }


class BlockedTimeSeriesCV:
    """
    Blocked time series cross-validation to prevent leakage.
    
    Similar to TimeSeriesSplit but with gaps between folds.
    """
    
    def __init__(self, n_splits: int = 5, gap_size: int = 96, test_size: Optional[int] = None):
        """
        Initialize blocked time series CV.
        
        Args:
            n_splits: Number of splits
            gap_size: Gap between train and test
            test_size: Fixed test size (if None, uses expanding test sets)
        """
        self.n_splits = n_splits
        self.gap_size = gap_size
        self.test_size = test_size
    
    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set."""
        n_samples = len(X)
        
        # Calculate fold sizes
        if self.test_size is not None:
            test_fold_size = self.test_size
        else:
            test_fold_size = n_samples // (self.n_splits + 1)
        
        indices = np.arange(n_samples)
        
        for i in range(self.n_splits):
            # Calculate test position
            test_start = n_samples - (self.n_splits - i) * test_fold_size
            test_end = test_start + test_fold_size
            
            # Calculate train position with gap
            train_end = test_start - self.gap_size
            
            if train_end <= 0:
                continue
            
            train_indices = indices[:train_end]
            test_indices = indices[test_start:test_end]
            
            yield train_indices, test_indices
