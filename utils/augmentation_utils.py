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

        # FIXED: Don't mix classification labels
        # Keep original labels (no mixing for classification)
        y_direction_mixed = y_direction  # Don't mix classification labels
        
        # Mix regression targets with actual cut ratio
        y_ohlc_mixed = actual_lam * y_ohlc + (1 - actual_lam) * y_ohlc[indices]
        y_volatility_mixed = actual_lam * y_volatility + (1 - actual_lam) * y_volatility[indices]

        return x_mixed, y_direction_mixed, y_ohlc_mixed, y_volatility_mixed


class TimeSeriesAugmentation:
    """Advanced time series augmentation techniques - SAFE VERSION."""

    def __init__(self, noise_std: float = 0.01, scale_range: Tuple[float, float] = (0.9, 1.1), config: Optional[Dict[str, Any]] = None):
        self.noise_std = noise_std
        self.scale_range = scale_range
        
        # Extended config-driven options
        if config:
            aug_config = config.get('training', {})
            self.use_noise = aug_config.get('use_noise_augmentation', True)
            self.use_scaling = aug_config.get('use_scaling_augmentation', True)
            self.use_window_masking = aug_config.get('use_window_masking', False)
            self.mask_ratio = aug_config.get('window_mask_ratio', 0.1)
            self.use_jitter = aug_config.get('use_jitter_augmentation', False)
            self.jitter_std = aug_config.get('jitter_std', 0.001)
            self.noise_prob = aug_config.get('noise_probability', 0.5)
            self.scale_prob = aug_config.get('scale_probability', 0.5)
            self.mask_prob = aug_config.get('mask_probability', 0.1)
            self.jitter_prob = aug_config.get('jitter_probability', 0.1)
        else:
            # Default values
            self.use_noise = True
            self.use_scaling = True
            self.use_window_masking = False
            self.mask_ratio = 0.1
            self.use_jitter = False
            self.jitter_std = 0.001
            self.noise_prob = 0.5
            self.scale_prob = 0.5
            self.mask_prob = 0.1
            self.jitter_prob = 0.1

    def __call__(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        if not training:
            return x
            
        # Work on a copy to avoid modifying original
        x_aug = x.clone()
        
        # Add Gaussian noise (SAFE - doesn't leak future info)
        if self.use_noise and self.noise_std > 0 and np.random.random() < self.noise_prob:
            noise = torch.randn_like(x_aug) * self.noise_std
            x_aug = x_aug + noise

        # Random scaling (SAFE - preserves relative patterns)
        if self.use_scaling and np.random.random() < self.scale_prob:
            scale = np.random.uniform(*self.scale_range)
            x_aug = x_aug * scale

        # Window masking/dropout (SAFE - similar to dropout but for time series)
        if self.use_window_masking and np.random.random() < self.mask_prob:
            # Randomly mask windows
            seq_len = x_aug.shape[1]
            mask_len = max(1, int(seq_len * self.mask_ratio))
            mask_start = np.random.randint(0, seq_len - mask_len + 1)
            x_aug[:, mask_start:mask_start+mask_len] *= 0.1  # Soft masking
        
        # Jittering (SAFE - small random perturbations)
        if self.use_jitter and self.jitter_std > 0 and np.random.random() < self.jitter_prob:
            jitter = torch.randn_like(x_aug) * self.jitter_std
            x_aug = x_aug + jitter

        return x_aug
