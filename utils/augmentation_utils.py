import torch
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable

class MixUp:
    """MixUp augmentation for time series data - FIXED for classification targets."""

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

        # FIXED: For classification, we need to return mixed one-hot or keep original labels
        # Option 1: Keep original labels (no mixing for classification)
        y_direction_mixed = y_direction  # Don't mix classification labels
        
        # Option 2: Convert to one-hot for mixing (commented out)
        # num_classes = int(y_direction.max().item()) + 1
        # y_dir_onehot = torch.zeros(batch_size, num_classes, device=y_direction.device)
        # y_dir_onehot.scatter_(1, y_direction.unsqueeze(1), 1)
        # y_direction_mixed = lam * y_dir_onehot + (1 - lam) * y_dir_onehot[indices]
        
        # Mix regression targets normally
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
    """Advanced time series augmentation techniques - SAFE VERSION."""

    def __init__(self, noise_std: float = 0.01, scale_range: Tuple[float, float] = (0.9, 1.1)):
        self.noise_std = noise_std
        self.scale_range = scale_range

    def __call__(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        if not training:
            return x
            
        # Work on a copy to avoid modifying original
        x_aug = x.clone()
        
        # Add Gaussian noise (SAFE - doesn't leak future info)
        if self.noise_std > 0 and np.random.random() < 0.5:
            noise = torch.randn_like(x_aug) * self.noise_std
            x_aug = x_aug + noise

        # Random scaling (SAFE - preserves relative patterns)
        if np.random.random() < 0.5:
            scale = np.random.uniform(*self.scale_range)
            x_aug = x_aug * scale

        # REMOVED: Time warping/shifting as it can break temporal alignment
        # Time shifts can cause misalignment between features and targets
        
        # Add window dropout (SAFE - similar to dropout but for time series)
        if np.random.random() < 0.1:
            # Randomly zero out small windows (5% of sequence)
            seq_len = x_aug.shape[1]
            dropout_len = max(1, int(seq_len * 0.05))
            dropout_start = np.random.randint(0, seq_len - dropout_len)
            x_aug[:, dropout_start:dropout_start+dropout_len] *= 0.1  # Soft dropout

        return x_aug
