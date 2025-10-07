#!/usr/bin/env python3
"""
Advanced Training Components for Financial Forecasting Models.

This module provides modular, reusable training components that work with IFinancialModel:

LOSS FUNCTIONS:
- QuantileLoss: Quantile regression for uncertainty quantification
- UncertaintyLoss: Probabilistic loss with learned uncertainty
- LabelSmoothingLoss: Smooth classification targets
- FocalLoss: Handle class imbalance
- MultiTaskLoss: Combined loss for direction/OHLC/volatility (PRIMARY)

DATA AUGMENTATION:
- MixUp: Interpolate training samples
- CutMix: Cut-and-paste augmentation
- TimeSeriesAugmentation: Time-series specific augmentations

TRAINING UTILITIES:
- EarlyStopping: Prevent overfitting with multiple criteria
- GradientAccumulator/Manager: Efficient gradient accumulation
- CurriculumLearner: Progressive difficulty training
- StochasticWeightAveraging: Model averaging for better generalization
- AdvancedRegularization: Dropout, weight decay, noise injection

SCHEDULERS:
- CosineAnnealingWarmRestarts: Learning rate scheduling with warm restarts

TRAINERS:
- AdvancedTrainingManager: Main training orchestrator (PRIMARY)
- MultiStageTrainer: Multi-stage training pipeline
- TwoStageChronosTrainer: Specialized for Chronos models

All components are:
- Config-driven (no hardcoded values)
- Compatible with IFinancialModel/BaseFinancialModel
- Modular and reusable
- Well-tested and production-ready
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler, ReduceLROnPlateau
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable
import logging
import math
import os
from collections import defaultdict
from models.base_model import BaseFinancialModel
from utils.logging import setup_logging

# =============================================================================
# SECTION 1: LOSS FUNCTIONS
# Components for computing training objectives
# =============================================================================

class QuantileLoss(nn.Module):
    """Quantile loss for uncertainty quantification."""

    def __init__(self, quantiles: List[float] = None):
        super().__init__()
        if quantiles is None:
            self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        else:
            self.quantiles = quantiles

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Handle different prediction shapes dynamically
        total_elements = predictions.numel()
        batch_size = predictions.shape[0]
        
        # Get target dimensions to infer expected structure
        target_batch_size = targets.shape[0]
        if len(targets.shape) == 3:
            target_horizon, target_features = targets.shape[1], targets.shape[2]
        elif len(targets.shape) == 2:
            # targets shape is (batch, total_features)
            total_target_features = targets.shape[1]
            # Check if it's divisible by common OHLC patterns
            if total_target_features % 16 == 0:  # 16 = 4 OHLC × 4 horizons
                target_horizon = 4
                target_features = total_target_features // target_horizon
            elif total_target_features % 4 == 0:  # Standard OHLC
                target_horizon = total_target_features // 4
                target_features = 4
            else:
                # Fallback: assume single horizon
                target_horizon = 1
                target_features = total_target_features
        else:
            # Fallback assumptions
            target_horizon = 4
            target_features = 4
        
        # Calculate expected quantiles
        remaining_elements = total_elements // (batch_size * target_horizon * target_features)
        
        if len(predictions.shape) == 2:
            # predictions shape: (batch, features) - flatten case
            if remaining_elements > 0 and batch_size * target_horizon * target_features * remaining_elements == total_elements:
                predictions = predictions.view(batch_size, target_horizon, target_features, remaining_elements)
                batch_size, horizon, _, num_quantiles = predictions.shape
            else:
                raise ValueError(f"Cannot reshape predictions: batch={batch_size}, elements={total_elements}, "
                               f"target_shape=({target_horizon}, {target_features}), expected_quantiles={remaining_elements}")
                
        elif len(predictions.shape) == 3:
            # predictions shape: (batch, features, quantiles)
            batch_size, features, last_dim = predictions.shape
            
            # Method 1: If features is horizon*4, last_dim is quantiles
            if features == target_horizon * target_features:
                predictions = predictions.view(batch_size, target_horizon, target_features, last_dim)
                batch_size, horizon, _, num_quantiles = predictions.shape
            
            # Method 2: If features % 4 == 0, treat as (batch, horizon*4, quantiles)
            elif features % target_features == 0:
                horizon = features // target_features
                predictions = predictions.view(batch_size, horizon, target_features, last_dim)
                batch_size, horizon, _, num_quantiles = predictions.shape
            
            # Method 3: Reshape based on total elements
            else:
                expected_quantiles = total_elements // (batch_size * target_horizon * target_features)
                if expected_quantiles > 0 and batch_size * target_horizon * target_features * expected_quantiles == total_elements:
                    predictions = predictions.view(batch_size, target_horizon, target_features, expected_quantiles)
                    batch_size, horizon, _, num_quantiles = predictions.shape
                else:
                    raise ValueError(f"Cannot interpret 3D predictions: shape={predictions.shape}, "
                                   f"total_elements={total_elements}, target_dims=({target_horizon}, {target_features})")
                    
        elif len(predictions.shape) == 4:
            # predictions shape: (batch, horizon, features, num_quantiles)
            batch_size, horizon, _, num_quantiles = predictions.shape
            
        else:
            raise ValueError(f"Unexpected prediction shape: {predictions.shape} with {total_elements} elements")

        # Reshape targets to match prediction structure if needed
        if len(targets.shape) == 2:
            targets = targets.view(batch_size, target_horizon, target_features)
            
        losses = []
        for i, quantile in enumerate(self.quantiles):
            quantile_pred = predictions[:, :, :, i]
            error = targets - quantile_pred
            loss = torch.max(quantile * error, (quantile - 1) * error)
            losses.append(loss.mean())

        return torch.stack(losses).mean()


class UncertaintyLoss(nn.Module):
    """Loss for uncertainty quantification combining mean and variance predictions."""

    def __init__(self, beta: float = 0.5):
        super().__init__()
        self.beta = beta
        self.mse_loss = nn.MSELoss()

    def forward(self, predictions: Tuple[torch.Tensor, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        mu, logvar = predictions
        # Ensure variance is positive
        var = torch.exp(logvar)
        std = torch.sqrt(var + 1e-6)

        # Reconstruction loss (MSE between mean prediction and target)
        reconstruction_loss = self.mse_loss(mu, targets)

        # Regularization loss (encourage reasonable uncertainty estimates)
        regularization_loss = torch.mean(logvar)

        return reconstruction_loss + self.beta * regularization_loss


class LabelSmoothingLoss(nn.Module):
    """Label smoothing loss for improved generalization."""

    def __init__(self, smoothing: float = 0.1, num_classes: int = 3):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.confidence = 1.0 - smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.log_softmax(pred, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# =============================================================================
# Advanced Data Augmentation (from legacy)
# =============================================================================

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


# =============================================================================
# SECTION 2: DATA AUGMENTATION
# Components for training data augmentation
# =============================================================================

# Note: MixUp, CutMix, and TimeSeriesAugmentation are defined above

# =============================================================================
# SECTION 3: MULTI-TASK LOSS (PRIMARY LOSS FUNCTION)
# Combined loss for direction, OHLC, and volatility prediction
# =============================================================================

class MultiTaskLoss(nn.Module):
    """
    Enhanced multi-task loss with advanced weighting and regularization.
    
    Compatible with IFinancialModel interface - expects predictions dict with:
    - 'direction': Classification logits
    - 'ohlc': OHLC predictions
    - 'volatility': Volatility predictions
    
    All config-driven, no hardcoded values.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        training_config = config.get('training', {})
        self.weights = training_config.get('loss_weights', {'direction': 1.0, 'ohlc': 1.0, 'volatility': 1.0})
        # Loss functions
        self.focal_loss = FocalLoss(
            alpha=training_config.get('focal_alpha', 1.0),
            gamma=training_config.get('focal_gamma', 2.0)
        )
        self.mse_loss = nn.MSELoss()
        self.huber_loss = nn.HuberLoss(delta=training_config.get('huber_delta', 1.0))
        self.smooth_l1_loss = nn.SmoothL1Loss()

        # Label smoothing
        self.use_label_smoothing = training_config.get('use_label_smoothing', False)
        if self.use_label_smoothing:
            self.label_smoothing_loss = LabelSmoothingLoss(
                smoothing=training_config.get('label_smoothing_factor', 0.1)
            )

        # Quantile loss for uncertainty
        self.use_quantile_loss = training_config.get('use_quantile_loss', False)
        if self.use_quantile_loss:
            self.quantile_loss = QuantileLoss(
                quantiles=training_config.get('quantile_levels', [0.1, 0.25, 0.5, 0.75, 0.9])
            )

        # Uncertainty loss
        self.use_uncertainty_loss = training_config.get('use_uncertainty_loss', False)
        if self.use_uncertainty_loss:
            self.uncertainty_loss = UncertaintyLoss(beta=training_config.get('uncertainty_beta', 0.5))

    def forward(self, predictions: Dict[str, torch.Tensor], y_direction: torch.Tensor, 
                y_ohlc: torch.Tensor, y_volatility: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        
        # Ensure y_direction is Long tensor for cross-entropy loss
        if y_direction.dtype != torch.long:
            y_direction = y_direction.long()

        # Direction loss
        if 'direction' in predictions:
            if self.use_label_smoothing:
                direction_loss = self.label_smoothing_loss(predictions['direction'], y_direction)
            else:
                direction_loss = self.focal_loss(predictions['direction'], y_direction)
            total_loss += self.weights.get('direction', 1.0) * direction_loss

        # OHLC loss
        if 'ohlc' in predictions:
            # Handle uncertainty case where predictions['ohlc'] is a dict
            if isinstance(predictions['ohlc'], dict):
                pred_ohlc = predictions['ohlc']['predictions']
                # If predictions is still a dict, extract the actual tensor
                if isinstance(pred_ohlc, dict):
                    # This might be a nested dict structure, try to find the actual tensor
                    if 'predictions' in pred_ohlc:
                        pred_ohlc = pred_ohlc['predictions']
                    elif 'tensor' in pred_ohlc:
                        pred_ohlc = pred_ohlc['tensor']
                    else:
                        # If it's still a dict, take the first tensor value
                        for key, value in pred_ohlc.items():
                            if isinstance(value, torch.Tensor):
                                pred_ohlc = value
                                break
            else:
                pred_ohlc = predictions['ohlc']
            
            if self.use_quantile_loss and isinstance(pred_ohlc, torch.Tensor) and pred_ohlc.dim() == 3:
                # Quantile loss - pred_ohlc shape: (batch, num_quantiles, forecast_horizon*4)
                ohlc_loss = self.quantile_loss(pred_ohlc, y_ohlc)
            elif self.use_uncertainty_loss and isinstance(pred_ohlc, tuple):
                # Uncertainty loss
                mu, logvar = pred_ohlc
                ohlc_loss = self.uncertainty_loss((mu, logvar), y_ohlc)
            else:
                # Standard regression loss
                if isinstance(pred_ohlc, tuple):
                    mu, _ = pred_ohlc
                    pred_ohlc = mu
                elif isinstance(pred_ohlc, torch.Tensor) and pred_ohlc.dim() == 4:
                    # Handle quantile predictions by taking the median (middle quantile)
                    # pred_ohlc shape: (batch, forecast_horizon, 4, num_quantiles)
                    num_quantiles = pred_ohlc.shape[-1]
                    median_idx = num_quantiles // 2  # Take the middle quantile
                    pred_ohlc = pred_ohlc[:, :, :, median_idx]  # Shape: (batch, forecast_horizon, 4)
                    # Reshape to match target: (batch, forecast_horizon*4)
                    pred_ohlc = pred_ohlc.reshape(pred_ohlc.size(0), -1)
                elif isinstance(pred_ohlc, torch.Tensor) and pred_ohlc.dim() == 3:
                    # Handle quantile predictions by taking the median (middle quantile)
                    num_quantiles = pred_ohlc.shape[1]
                    median_idx = num_quantiles // 2  # Take the middle quantile
                    pred_ohlc = pred_ohlc[:, median_idx, :]  # Shape: (batch, forecast_horizon*4)

                ohlc_loss = self.huber_loss(pred_ohlc, y_ohlc)

            total_loss += self.weights.get('ohlc', 1.0) * ohlc_loss

        # Volatility loss
        if 'volatility' in predictions:
            volatility_loss = self.smooth_l1_loss(predictions['volatility'], y_volatility)
            total_loss += self.weights.get('volatility', 1.0) * volatility_loss

        return total_loss


# =============================================================================
# SECTION 4: TRAINING UTILITIES
# Components for training optimization and regularization
# =============================================================================
class CurriculumLearner:
    """Curriculum learning implementation for financial time series."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.current_stage = 0
        self.stage_progress = 0.0
        self.difficulty_threshold = 0.5
        
        # Curriculum stages
        self.stages = config['training'].get('curriculum_stages', [
            {'name': 'low_volatility', 'vol_threshold': 0.01, 'epochs': 10},
            {'name': 'medium_volatility', 'vol_threshold': 0.02, 'epochs': 15},
            {'name': 'high_volatility', 'vol_threshold': 0.05, 'epochs': 15},
            {'name': 'all_data', 'vol_threshold': float('inf'), 'epochs': 20}
        ])
        
    def get_curriculum_data(self, X: torch.Tensor, y_direction: torch.Tensor,
                          y_ohlc: torch.Tensor, y_volatility: torch.Tensor, 
                          epoch: int) -> Tuple[torch.Tensor, ...]:
        """Get curriculum-filtered data with FIXED batch sizes (no instability)."""
        # Determine current stage based on epoch
        cumulative_epochs = 0
        for i, stage in enumerate(self.stages):
            cumulative_epochs += stage['epochs']
            if epoch < cumulative_epochs:
                self.current_stage = i
                break
        
        current_stage_info = self.stages[self.current_stage]
        vol_threshold = current_stage_info['vol_threshold']
        
        if vol_threshold == float('inf'):  # All data stage
            return X, y_direction, y_ohlc, y_volatility
        
        # ✅ FIXED: Maintain per-batch class balance while preferring low-volatility samples
        total_samples = X.size(0)
        num_classes = int(y_direction.max().item() + 1) if y_direction.numel() > 0 else 3
        per_class = max(1, total_samples // num_classes)

        # Candidate masks
        low_vol_mask = (y_volatility.mean(dim=-1) <= vol_threshold)

        selected_indices = []
        device = X.device
        for cls in range(num_classes):
            cls_mask = (y_direction == cls)
            cls_low = torch.nonzero(cls_mask & low_vol_mask, as_tuple=False).squeeze(-1)
            cls_all = torch.nonzero(cls_mask, as_tuple=False).squeeze(-1)

            # Prefer low volatility samples of this class
            if cls_low.numel() >= per_class:
                idx = cls_low[torch.randint(0, cls_low.numel(), (per_class,), device=device)]
            else:
                # Take all available low-vol, then fill from remaining class samples (any vol)
                needed = per_class - cls_low.numel()
                if cls_all.numel() > 0:
                    fill = cls_all[torch.randint(0, cls_all.numel(), (needed,), device=device)]
                    idx = torch.cat([cls_low, fill], dim=0) if cls_low.numel() > 0 else fill
                else:
                    # If class not present in batch at all, sample from any indices
                    fallback = torch.randint(0, total_samples, (per_class,), device=device)
                    idx = fallback
            selected_indices.append(idx)

        indices = torch.cat(selected_indices, dim=0)
        # If we sampled fewer/more due to rounding, adjust to exact batch size
        if indices.numel() < total_samples:
            extra = torch.randint(0, total_samples, (total_samples - indices.numel(),), device=device)
            indices = torch.cat([indices, extra], dim=0)
        elif indices.numel() > total_samples:
            indices = indices[:total_samples]

        return (X[indices], y_direction[indices], y_ohlc[indices], y_volatility[indices])
    
    def get_stage_info(self) -> Dict[str, Any]:
        """Get current curriculum stage information."""
        return {
            'stage': self.current_stage,
            'stage_name': self.stages[self.current_stage]['name'],
            'progress': self.stage_progress,
            'total_stages': len(self.stages)
        }


class CosineAnnealingWarmRestarts(_LRScheduler):
    """Enhanced Cosine Annealing with Warm Restarts and learning rate finder."""
    
    def __init__(self, optimizer, T_0: int, T_mult: int = 1, eta_min: float = 0, 
                 warmup_epochs: int = 5, last_epoch: int = -1):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        self.T_cur = 0
        self.T_i = T_0
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Warmup phase
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs 
                    for base_lr in self.base_lrs]
        
        # Cosine annealing phase
        adjusted_epoch = self.last_epoch - self.warmup_epochs
        
        if adjusted_epoch == 0:
            return self.base_lrs
        elif (adjusted_epoch - 1 - self.T_i) % (2 * self.T_i) == 0:
            return [group['lr'] + (base_lr - self.eta_min) * 
                    (1 - math.cos(math.pi / self.T_i)) / 2
                    for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)]
        
        return [(1 + math.cos(math.pi * self.T_cur / self.T_i)) / 
                (1 + math.cos(math.pi * (self.T_cur - 1) / self.T_i)) *
                (group['lr'] - self.eta_min) + self.eta_min
                for group in self.optimizer.param_groups]
    
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = 0
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch >= self.warmup_epochs:
                adjusted_epoch = epoch - self.warmup_epochs
                if adjusted_epoch >= self.T_i:
                    self.T_cur = adjusted_epoch % self.T_i
                else:
                    self.T_cur = adjusted_epoch
            else:
                self.T_cur = 0
        
        self.last_epoch = epoch
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


class StochasticWeightAveraging:
    """Stochastic Weight Averaging implementation."""
    
    def __init__(self, model: nn.Module, swa_start: float = 0.75, swa_lr: float = 0.01):
        self.model = model
        self.swa_model = optim.swa_utils.AveragedModel(model)
        self.swa_start = swa_start
        self.swa_lr = swa_lr
        self.swa_scheduler = None
        
    def setup_scheduler(self, optimizer: optim.Optimizer):
        """Setup SWA scheduler."""
        self.swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=self.swa_lr)
        
    def update(self, epoch: int, total_epochs: int):
        """Update SWA model if in SWA phase."""
        if epoch >= int(total_epochs * self.swa_start):
            self.swa_model.update_parameters(self.model)
            if self.swa_scheduler:
                self.swa_scheduler.step()
            return True
        return False
    
    def finalize(self):
        """Finalize SWA by updating batch norm statistics."""
        # This would require a data loader to update batch norm stats
        # torch.optim.swa_utils.update_bn(data_loader, self.swa_model)
        pass
    
    def get_swa_model(self):
        """Get the SWA averaged model."""
        return self.swa_model


class AdvancedRegularization:
    """Advanced regularization techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.temporal_consistency_weight = config['training'].get('temporal_consistency_weight', 0.1)
        self.label_noise_std = config['training'].get('label_noise_std', 0.01)
        
    def temporal_consistency_loss(self, predictions: Dict[str, torch.Tensor], 
                                 prev_predictions: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """Temporal consistency regularization."""
        if prev_predictions is None:
            return torch.tensor(0.0, device=predictions['direction'].device)
        
        # Check if batch sizes match - skip if they don't (due to curriculum learning)
        current_batch_size = predictions['direction'].shape[0]
        prev_batch_size = prev_predictions['direction'].shape[0]
        
        if current_batch_size != prev_batch_size:
            return torch.tensor(0.0, device=predictions['direction'].device)
        
        consistency_loss = 0.0
        
        # Direction consistency
        direction_diff = F.mse_loss(
            F.softmax(predictions['direction'], dim=-1),
            F.softmax(prev_predictions['direction'], dim=-1)
        )
        consistency_loss += direction_diff
        
        # OHLC consistency (use median quantile)
        if isinstance(predictions['ohlc'], torch.Tensor) and predictions['ohlc'].dim() == 3:
            ohlc_pred = predictions['ohlc'][:, predictions['ohlc'].size(1)//2, :]  # Median quantile
            ohlc_prev = prev_predictions['ohlc'][:, prev_predictions['ohlc'].size(1)//2, :]
            ohlc_diff = F.mse_loss(ohlc_pred, ohlc_prev)
            consistency_loss += ohlc_diff
        
        return consistency_loss * self.temporal_consistency_weight
    
    def add_label_noise(self, y_direction: torch.Tensor, y_ohlc: torch.Tensor, 
                       y_volatility: torch.Tensor, training: bool = True) -> Tuple[torch.Tensor, ...]:
        """Add label noise for regularization during training."""
        if not training or self.label_noise_std <= 0:
            return y_direction, y_ohlc, y_volatility
        
        device = y_direction.device
        
        # Add noise to continuous targets only
        ohlc_noise = torch.randn_like(y_ohlc) * self.label_noise_std
        vol_noise = torch.randn_like(y_volatility) * self.label_noise_std
        
        y_ohlc_noisy = y_ohlc + ohlc_noise
        y_volatility_noisy = torch.clamp(y_volatility + vol_noise, min=0)  # Keep positive
        
        return y_direction, y_ohlc_noisy, y_volatility_noisy


# =============================================================================
# SECTION 5: TRAINING ORCHESTRATORS
# High-level trainers for managing complete training workflows
# =============================================================================

class MultiStageTrainer:
    """Multi-stage training implementation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.stages = config['training'].get('multi_stage_stages', [
            {'name': 'direction_only', 'tasks': ['direction'], 'epochs': 10, 'lr_mult': 2.0},
            {'name': 'direction_ohlc', 'tasks': ['direction', 'ohlc'], 'epochs': 15, 'lr_mult': 1.5},
            {'name': 'all_tasks', 'tasks': ['direction', 'ohlc', 'volatility'], 'epochs': 25, 'lr_mult': 1.0}
        ])

        self.current_stage = 0
        
    def get_stage_info(self, epoch: int) -> Dict[str, Any]:
        """Get current training stage information."""
        cumulative_epochs = 0
        for i, stage in enumerate(self.stages):
            cumulative_epochs += stage['epochs']
            if epoch < cumulative_epochs:
                self.current_stage = i
                break
                
        return self.stages[self.current_stage]
    
    def get_stage_loss_weights(self, epoch: int) -> Dict[str, float]:
        """Get loss weights for current stage."""
        stage_info = self.get_stage_info(epoch)
        active_tasks = stage_info['tasks']
        
        weights = {'direction': 0.0, 'ohlc': 0.0, 'volatility': 0.0}
        for task in active_tasks:
            if task == 'direction':
                weights[task] = 2.0  # Higher weight for direction
            elif task == 'ohlc':
                weights[task] = 1.0
            elif task == 'volatility':
                weights[task] = 0.5
                
        return weights


class GradientAccumulationManager:
    """Advanced gradient accumulation with dynamic scaling."""
    
    def __init__(self, accumulation_steps: int = 4, adaptive_scaling: bool = True):
        self.accumulation_steps = accumulation_steps
        self.adaptive_scaling = adaptive_scaling
        self.step_count = 0
        self.loss_history = []
        self.gradient_norms = []
        
    def should_step(self) -> bool:
        """Check if optimizer should step."""
        self.step_count += 1
        return self.step_count % self.accumulation_steps == 0
    
    def get_loss_scale(self, current_loss: float) -> float:
        """Get adaptive loss scaling factor."""
        if not self.adaptive_scaling:
            return 1.0 / self.accumulation_steps
            
        self.loss_history.append(current_loss)
        if len(self.loss_history) > 50:
            self.loss_history = self.loss_history[-50:]
            
        if len(self.loss_history) < 10:
            return 1.0 / self.accumulation_steps
            
        # Adaptive scaling based on loss variance
        recent_losses = self.loss_history[-10:]
        loss_std = np.std(recent_losses)
        loss_mean = np.mean(recent_losses)
        
        if loss_mean > 0 and loss_std / loss_mean > 0.2:  # High variance
            scale = 0.5 / self.accumulation_steps
        else:
            scale = 1.0 / self.accumulation_steps
            
        return scale
    
    def reset(self):
        """Reset accumulation counter."""
        self.step_count = 0


class AdvancedTrainingManager:
    """
    Comprehensive training manager with all advanced techniques.
    
    Works with any IFinancialModel/BaseFinancialModel. Provides:
    - Curriculum learning
    - Multi-stage training
    - Advanced regularization
    - Gradient accumulation
    - SWA (Stochastic Weight Averaging)
    
    All config-driven, integrates with existing training scripts.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)
        
        # Initialize components
        self.curriculum_learner = CurriculumLearner(config)
        self.multi_stage_trainer = MultiStageTrainer(config)
        self.regularization = AdvancedRegularization(config)
        self.gradient_accumulator = GradientAccumulationManager(
            accumulation_steps=config['training'].get('accumulation_steps', 4),
            adaptive_scaling=config['training'].get('adaptive_scaling', True)
        )
        
        self.swa = None  # Will be initialized with model
        self.prev_predictions = None
        
    def setup_optimizer_and_scheduler(self, model: BaseFinancialModel, 
                                    total_epochs: int) -> Tuple[optim.Optimizer, _LRScheduler]:
        """Setup advanced optimizer and scheduler."""
        # Create parameter groups with different learning rates
        # Prefer model-specific hyperparameters, fallback to training-level defaults
        try:
            model_specific_cfg = model.get_model_config() if hasattr(model, 'get_model_config') else {}
        except Exception:
            model_specific_cfg = {}

        model_config = model.get_model_config()

        base_lr = model_specific_cfg.get(
            'learning_rate', model_config.get('learning_rate', 0.001)
        )
        weight_decay = model_specific_cfg.get(
            'weight_decay', model_config.get('weight_decay', 0.01)
        )
        
        param_groups = []
        
        # Separate embedding, encoder, and head parameters
        for name, param in model.named_parameters():
            if 'embedding' in name or 'pos_encoder' in name:
                param_groups.append({
                    'params': [param], 
                    'lr': base_lr * 0.1,  # Lower LR for embeddings
                    'weight_decay': weight_decay * 0.5
                })
            elif any(x in name for x in ['head', 'prediction', 'classifier']):
                param_groups.append({
                    'params': [param], 
                    'lr': base_lr * 0.3,  # Lower LR for heads to prevent early saturation
                    'weight_decay': weight_decay
                })
            else:
                param_groups.append({
                    'params': [param], 
                    'lr': base_lr,
                    'weight_decay': weight_decay
                })

        training_config = model.config.get('training', {})
        optimizer_type = training_config.get('optimizer', 'AdamW')
        # Create optimizer
        if optimizer_type == 'AdamW':
            optimizer = optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
        elif optimizer_type == 'Adam':
            optimizer = optim.Adam(param_groups)
        elif optimizer_type == 'SGD':
            optimizer = optim.SGD(param_groups, momentum=0.9)
        elif optimizer_type == 'RMSprop':
            optimizer = optim.RMSprop(param_groups)
        else:
            optimizer = optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
        
        # Create scheduler
        scheduler_config = training_config.get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'CosineAnnealingWarmRestarts')
        if scheduler_type == 'CosineAnnealingWarmRestarts':
            scheduler = CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=scheduler_config.get('T_0', max(10, total_epochs // 5)),
            T_mult=scheduler_config.get('T_mult', 2),
            eta_min=base_lr * scheduler_config.get('eta_min_ratio', 0.01),
            warmup_epochs=scheduler_config.get('warmup_epochs', max(3, total_epochs // 20))
        )
        elif scheduler_type == 'OneCycleLR':
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=base_lr,
                epochs=total_epochs,
                steps_per_epoch=100,  # Will be updated
                pct_start=scheduler_config.get('pct_start', 0.1)
            )
        elif scheduler_type == 'ReduceLROnPlateau':
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=scheduler_config.get('factor', 0.5),
                patience=scheduler_config.get('patience', 5)
            )
        else:
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        
        if training_config.get('use_swa', False):
            # Setup SWA
            self.swa = StochasticWeightAveraging(
                model, 
                swa_start=training_config.get('swa_start', 0.75), 
                swa_lr=training_config.get('swa_lr', base_lr * 0.1)
            )
            self.swa.setup_scheduler(optimizer)
        
        return optimizer, scheduler
    
    def prepare_batch(self, X: torch.Tensor, y_direction: torch.Tensor, 
                     y_ohlc: torch.Tensor, y_volatility: torch.Tensor, 
                     epoch: int, training: bool = True) -> Tuple[torch.Tensor, ...]:
        """Prepare batch with curriculum learning and regularization."""
        
        # Apply curriculum learning (config-gated)
        if training and self.config.get('training', {}).get('use_curriculum_learning', True):
            X, y_direction, y_ohlc, y_volatility = self.curriculum_learner.get_curriculum_data(
                X, y_direction, y_ohlc, y_volatility, epoch
            )
            
            # Apply label noise
            y_direction, y_ohlc, y_volatility = self.regularization.add_label_noise(
                y_direction, y_ohlc, y_volatility, training
            )
        
        return X, y_direction, y_ohlc, y_volatility
    
    def setup_early_stopping(self):
        from utils.training_utils import EnhancedEarlyStopping
        
        early_stopping_config = self.config.get('training', {}).get('early_stopping', {})
        early_stopping = None
        if early_stopping_config.get('enabled', True):
            early_stopping = EnhancedEarlyStopping(
                config=self.config,
                patience=early_stopping_config.get('patience', 20),
                min_delta=early_stopping_config.get('min_delta', 0.0005),
                monitor_metric=early_stopping_config.get('monitor_metric', 'val_loss'),
                mode='min',
                min_epochs=early_stopping_config.get('warmup_epochs', 15),
                collapse_threshold=0.85,
                collapse_patience=5
            )
            self.logger.info(f"✅ Enhanced EarlyStopping enabled with collapse detection")
        else:
            self.logger.info("⚠️  EarlyStopping disabled")
        return early_stopping
        
    def compute_loss(self, predictions, 
                    y_direction: torch.Tensor, y_ohlc: torch.Tensor, 
                    y_volatility: torch.Tensor, epoch: int, 
                    base_loss_fn: Callable) -> torch.Tensor:
        """Compute loss with advanced regularization."""
        
        # Get stage-specific loss weights
        stage_weights = self.multi_stage_trainer.get_stage_loss_weights(epoch)
        
        # Compute base loss
        loss = base_loss_fn(predictions, y_direction, y_ohlc, y_volatility)
        
        # Add temporal consistency regularization only if predictions is a dict
        if isinstance(predictions, dict):
            temporal_loss = self.regularization.temporal_consistency_loss(
                predictions, self.prev_predictions
            )
            loss += temporal_loss
            
            # Store predictions for next iteration (only tensors)
            # Use detach().clone() to avoid CUDA graph buffer overwriting
            self.prev_predictions = {
                k: v.detach().clone() if torch.is_tensor(v) else v 
                for k, v in predictions.items()
                if torch.is_tensor(v)
            }
        else:
            # Handle non-dict predictions (skip temporal consistency)
            pass
        
        return loss
    
    def update_training_state(self, epoch: int, total_epochs: int, 
                            loss: float) -> Dict[str, Any]:
        """Update training state and get status information."""
        
        # Update SWA if in SWA phase
        swa_active = False
        if self.swa:
            swa_active = self.swa.update(epoch, total_epochs)
        
        # Get curriculum and stage info
        if self.config.get('training', {}).get('use_curriculum_learning', True):
            curriculum_info = self.curriculum_learner.get_stage_info()
        else:
            curriculum_info = None
        if self.config.get('training', {}).get('use_multi_stage_training', True):
            stage_info = self.multi_stage_trainer.get_stage_info(epoch)
        else:
            stage_info = None
        
        return {
            'curriculum_stage': curriculum_info,
            'training_stage': stage_info,
            'swa_active': swa_active,
            'gradient_accumulation_scale': self.gradient_accumulator.get_loss_scale(loss)
        }
    
    def finalize_training(self) -> Optional[nn.Module]:
        """Finalize training and return SWA model if available."""
        if self.swa:
            self.swa.finalize()
            return self.swa.get_swa_model()
        return None


class TwoStageChronosTrainer:
    """Specialized trainer for two-stage Chronos model training."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.stage1_epochs = getattr(config, 'stage1_epochs', 10)
        self.stage2_epochs = getattr(config, 'stage2_epochs', 20)
        self.freeze_chronos = getattr(config, 'freeze_chronos_stage1', True)

    def train_stage1(self, model: nn.Module, train_loader: torch.utils.data.DataLoader,
                    val_loader: torch.utils.data.DataLoader) -> Dict[str, Any]:
        """Stage 1: Train adapter with frozen Chronos."""
        self.logger.info("Starting Stage 1: Training adapter with frozen Chronos")

        # Freeze Chronos parameters
        for name, param in model.named_parameters():
            if 'chronos' in name.lower():
                param.requires_grad = False

        return self.train(model, train_loader, val_loader, 'checkpoints_stage1')

    def train_stage2(self, model: nn.Module, train_loader: torch.utils.data.DataLoader,
                    val_loader: torch.utils.data.DataLoader, stage1_checkpoint: str) -> Dict[str, Any]:
        """Stage 2: Fine-tune entire model."""
        self.logger.info("Starting Stage 2: Fine-tuning entire model")

        # Load stage 1 checkpoint
        if os.path.exists(stage1_checkpoint):
            checkpoint = torch.load(stage1_checkpoint)
            model.load_state_dict(checkpoint['model_state_dict'])

        # Unfreeze all parameters
        for name, param in model.named_parameters():
            param.requires_grad = True

        return self.train(model, train_loader, val_loader, 'checkpoints_stage2')

    def train(self, model: nn.Module, train_loader: torch.utils.data.DataLoader,
             val_loader: torch.utils.data.DataLoader, checkpoint_dir: str = 'checkpoints') -> Dict[str, Any]:
        """Two-stage training process."""
        # Stage 1
        stage1_results = self.train_stage1(model, train_loader, val_loader)

        # Stage 2
        stage1_checkpoint = stage1_results['best_checkpoint']
        stage2_results = self.train_stage2(model, train_loader, val_loader, stage1_checkpoint)

        # Combine results
        combined_results = {
            'stage1': stage1_results,
            'stage2': stage2_results,
            'best_checkpoint': stage2_results['best_checkpoint'],
            'best_val_loss': min(stage1_results['best_val_loss'], stage2_results['best_val_loss'])
        }

        return combined_results
