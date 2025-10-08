import torch
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable

class MixUp:
    """MixUp augmentation for time series data."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def __call__(self, x: torch.Tensor, y_direction: torch.Tensor,
                 y_ohlc: torch.Tensor, y_volatility: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.alpha <= 0:
            return x, y_direction, y_ohlc, y_volatility

        batch_size = x.size(0)
        lam = np.random.beta(self.alpha, self.alpha)

        # Randomly select indices for mixing
        indices = torch.randperm(batch_size, device=x.device)

        # Mix inputs
        x_mixed = lam * x + (1 - lam) * x[indices]

        # Mix targets
        y_direction_mixed = lam * y_direction + (1 - lam) * y_direction[indices]
        y_ohlc_mixed = lam * y_ohlc + (1 - lam) * y_ohlc[indices]
        y_volatility_mixed = lam * y_volatility + (1 - lam) * y_volatility[indices]

        return x_mixed, y_direction_mixed, y_ohlc_mixed, y_volatility_mixed


class CutMix:
    """CutMix augmentation for time series data."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def __call__(self, x: torch.Tensor, y_direction: torch.Tensor,
                 y_ohlc: torch.Tensor, y_volatility: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.alpha <= 0:
            return x, y_direction, y_ohlc, y_volatility

        batch_size, seq_len, features = x.shape
        lam = np.random.beta(self.alpha, self.alpha)

        # Randomly select indices for mixing
        indices = torch.randperm(batch_size, device=x.device)

        # Generate random rectangular region for cutmix
        cut_ratio = np.sqrt(1.0 - lam)
        cut_seq_len = int(seq_len * cut_ratio)
        cut_feature_len = int(features * cut_ratio)

        # Random positions for cut region
        seq_start = np.random.randint(0, seq_len - cut_seq_len + 1)
        feature_start = np.random.randint(0, features - cut_feature_len + 1)

        # Create mixed input
        x_mixed = x.clone()
        x_mixed[:, seq_start:seq_start + cut_seq_len, feature_start:feature_start + cut_feature_len] = \
            x[indices, seq_start:seq_start + cut_seq_len, feature_start:feature_start + cut_feature_len]

        # Adjust lambda for the actual cut ratio
        actual_lam = 1 - (cut_seq_len * cut_feature_len) / (seq_len * features)

        # Mix targets
        y_direction_mixed = actual_lam * y_direction + (1 - actual_lam) * y_direction[indices]
        y_ohlc_mixed = actual_lam * y_ohlc + (1 - actual_lam) * y_ohlc[indices]
        y_volatility_mixed = actual_lam * y_volatility + (1 - actual_lam) * y_volatility[indices]

        return x_mixed, y_direction_mixed, y_ohlc_mixed, y_volatility_mixed


class TimeSeriesAugmentation:
    """Advanced time series augmentation techniques."""

    def __init__(self, noise_std: float = 0.01, scale_range: Tuple[float, float] = (0.9, 1.1)):
        self.noise_std = noise_std
        self.scale_range = scale_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Add Gaussian noise
        if self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise

        # Random scaling
        scale = np.random.uniform(*self.scale_range)
        x = x * scale

        # Random time warping (simple version)
        if np.random.random() < 0.1:
            # Simple time shift
            shift = np.random.randint(-2, 3)
            if shift > 0:
                x = torch.cat([x[:, shift:], x[:, :shift]], dim=1)
            elif shift < 0:
                x = torch.cat([x[:, :shift], x[:, -shift:]], dim=1)

        return x
