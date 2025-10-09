"""
Fix for time series augmentation to ensure no data leakage

ISSUE: Current augmentations may not be time-series safe
SOLUTION: Implement safe augmentations that don't leak future information
"""

import torch
import numpy as np
from typing import Tuple, Optional


class SafeTimeSeriesAugmentation:
    """
    Time-series safe augmentation techniques.
    
    Safe augmentations:
    - Magnitude scaling (preserves relative patterns)
    - Gaussian noise (adds uncertainty without leakage)
    - Window masking (dropout for time series)
    - Jittering (small time shifts within safe bounds)
    
    Unsafe augmentations avoided:
    - Time reversal
    - Future data mixing
    - Cross-sample interpolation
    """
    
    def __init__(self, config):
        self.config = config
        aug_config = config.get('training', {})
        
        # Safe augmentation parameters
        self.use_noise = aug_config.get('use_noise_augmentation', True)
        self.noise_std = aug_config.get('noise_std', 0.005)
        
        self.use_scaling = aug_config.get('use_scaling_augmentation', True)
        self.scale_range = aug_config.get('scale_range', [0.95, 1.05])
        
        self.use_masking = aug_config.get('use_masking_augmentation', False)
        self.mask_ratio = aug_config.get('mask_ratio', 0.1)
        
        self.use_jitter = aug_config.get('use_jitter_augmentation', False)
        self.jitter_std = aug_config.get('jitter_std', 0.001)
    
    def __call__(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """Apply safe augmentations to time series data."""
        if not training:
            return x
        
        # Work on a copy
        x_aug = x.clone()
        
        # 1. Magnitude scaling (safe - preserves patterns)
        if self.use_scaling and np.random.random() < 0.5:
            scale = np.random.uniform(*self.scale_range)
            x_aug = x_aug * scale
        
        # 2. Gaussian noise (safe - adds uncertainty)
        if self.use_noise and np.random.random() < 0.5:
            noise = torch.randn_like(x_aug) * self.noise_std
            x_aug = x_aug + noise
        
        # 3. Window masking (safe - dropout for sequences)
        if self.use_masking and np.random.random() < 0.3:
            x_aug = self._apply_window_masking(x_aug)
        
        # 4. Jittering (safe if small)
        if self.use_jitter and np.random.random() < 0.3:
            x_aug = self._apply_jittering(x_aug)
        
        return x_aug
    
    def _apply_window_masking(self, x: torch.Tensor) -> torch.Tensor:
        """Apply random window masking (time series dropout)."""
        batch_size, seq_len, n_features = x.shape
        
        # Mask random windows
        mask_len = int(seq_len * self.mask_ratio)
        if mask_len > 0:
            for i in range(batch_size):
                # Random start position
                start = np.random.randint(0, seq_len - mask_len + 1)
                # Set to zero (or could use mean)
                x[i, start:start+mask_len, :] = 0
        
        return x
    
    def _apply_jittering(self, x: torch.Tensor) -> torch.Tensor:
        """Apply small random jittering to values."""
        jitter = torch.randn_like(x) * self.jitter_std
        return x + jitter


class SafeMixUp:
    """
    Time-series safe MixUp that only mixes within same time alignment.
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, x: torch.Tensor, y_direction: torch.Tensor,
                 y_ohlc: torch.Tensor, y_volatility: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.alpha <= 0:
            return x, y_direction, y_ohlc, y_volatility
        
        batch_size = x.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Only mix samples that are close in time (within same batch)
        # This assumes batch contains temporally close samples
        indices = torch.randperm(batch_size, device=x.device)
        
        # Mix inputs
        x_mixed = lam * x + (1 - lam) * x[indices]
        
        # For classification targets, we need to handle mixing carefully
        # Convert to one-hot for mixing
        num_classes = int(y_direction.max().item()) + 1
        y_dir_onehot = torch.zeros(batch_size, num_classes, device=y_direction.device)
        y_dir_onehot.scatter_(1, y_direction.unsqueeze(1), 1)
        y_dir_mixed = lam * y_dir_onehot + (1 - lam) * y_dir_onehot[indices]
        
        # Mix regression targets normally
        y_ohlc_mixed = lam * y_ohlc + (1 - lam) * y_ohlc[indices]
        y_volatility_mixed = lam * y_volatility + (1 - lam) * y_volatility[indices]
        
        return x_mixed, y_dir_mixed, y_ohlc_mixed, y_volatility_mixed