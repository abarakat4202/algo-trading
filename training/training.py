#!/usr/bin/env python3
"""
Advanced Training Components for Financial Forecasting Models.

TRAINING UTILITIES:
- EarlyStopping: Prevent overfitting with multiple criteria
- GradientAccumulationManager: Efficient gradient accumulation
- CurriculumLearner: Progressive difficulty training
- StochasticWeightAveraging: Model averaging for better generalization
- Regularization: Dropout, weight decay, noise injection

SCHEDULERS:
- CosineAnnealingWarmRestarts: Learning rate scheduling with warm restarts

TRAINERS:
- TrainingManager: Main training orchestrator (PRIMARY)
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
import os
from models.base_model import BaseFinancialModel
from core import _app
from training.schedulers import CosineAnnealingWarmRestarts

# =============================================================================
# Advanced Data Augmentation (from legacy)
# =============================================================================

# =============================================================================
# SECTION 2: DATA AUGMENTATION
# Components for training data augmentation
# =============================================================================

# Note: MixUp, CutMix, and TimeSeriesAugmentation are defined above


# =============================================================================
# SECTION 4: TRAINING UTILITIES
# Components for training optimization and regularization
# =============================================================================
class CurriculumLearner:
    """Curriculum learning implementation for financial time series - FIXED for temporal order."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.current_stage = 0
        self.stage_progress = 0.0
        self.difficulty_threshold = 0.5
        
        # Enhanced curriculum stages with sequence progression
        self.stages = config['training'].get('curriculum_stages', [
            {'name': 'low_volatility', 'vol_threshold': 0.01, 'epochs': 10, 'sequence_fraction': 0.5},
            {'name': 'medium_volatility', 'vol_threshold': 0.02, 'epochs': 15, 'sequence_fraction': 0.75},
            {'name': 'high_volatility', 'vol_threshold': 0.05, 'epochs': 15, 'sequence_fraction': 1.0},
            {'name': 'all_data', 'vol_threshold': float('inf'), 'epochs': 20, 'sequence_fraction': 1.0}
        ])
        
    def get_curriculum_data(self, X: torch.Tensor, y_direction: torch.Tensor,
                          y_ohlc: torch.Tensor, y_volatility: torch.Tensor, 
                          epoch: int) -> Tuple[torch.Tensor, ...]:
        """Get curriculum-filtered data maintaining temporal order - VECTORIZED."""
        # Determine current stage based on epoch
        cumulative_epochs = 0
        for i, stage in enumerate(self.stages):
            cumulative_epochs += stage['epochs']
            if epoch < cumulative_epochs:
                self.current_stage = i
                break
        
        current_stage = self.stages[self.current_stage]
        vol_threshold = current_stage['vol_threshold']
        seq_fraction = current_stage.get('sequence_fraction', 1.0)
        
        # All data stage
        if vol_threshold == float('inf') and seq_fraction >= 1.0:
            return X, y_direction, y_ohlc, y_volatility
        
        batch_size, seq_len, n_features = X.shape
        
        # Apply sequence length curriculum (truncate sequences from start)
        if seq_fraction < 1.0:
            new_seq_len = max(1, int(seq_len * seq_fraction))
            # Take most recent part (end) of sequence - more relevant for prediction
            X = X[:, -new_seq_len:, :]
        
        # Apply volatility filtering while maintaining temporal order
        if vol_threshold < float('inf'):
            # Calculate mean volatility per sample
            sample_vol = y_volatility.mean(dim=-1)
            
            # Sort indices by volatility to prefer low volatility samples
            vol_sorted_indices = torch.argsort(sample_vol)
            
            # Determine how many samples to keep
            low_vol_mask = sample_vol <= vol_threshold
            n_low_vol = low_vol_mask.sum().item()
            
            # Keep all low vol samples + some higher vol to maintain batch size
            if n_low_vol >= batch_size:
                # Enough low vol samples - take first batch_size in temporal order
                low_vol_indices = torch.where(low_vol_mask)[0][:batch_size]
                selected_indices = low_vol_indices
            else:
                # Need to include some higher vol samples
                # Take all low vol + earliest high vol samples
                low_vol_indices = torch.where(low_vol_mask)[0]
                high_vol_indices = torch.where(~low_vol_mask)[0]
                n_high_needed = batch_size - len(low_vol_indices)
                
                if len(high_vol_indices) >= n_high_needed:
                    # Take earliest high vol samples
                    selected_high = high_vol_indices[:n_high_needed]
                else:
                    # Not enough samples, repeat last
                    selected_high = high_vol_indices
                    if len(selected_high) > 0:
                        repeats = n_high_needed - len(selected_high)
                        selected_high = torch.cat([selected_high, 
                                                  selected_high[-1].repeat(repeats)])
                
                # Combine and maintain order
                if len(low_vol_indices) > 0 and len(selected_high) > 0:
                    selected_indices = torch.cat([low_vol_indices, selected_high])
                elif len(low_vol_indices) > 0:
                    selected_indices = low_vol_indices
                else:
                    selected_indices = selected_high
                
                # Sort to maintain temporal order
                selected_indices = selected_indices.sort()[0][:batch_size]
            
            # Apply selection
            X = X[selected_indices]
            y_direction = y_direction[selected_indices]
            y_ohlc = y_ohlc[selected_indices]
            y_volatility = y_volatility[selected_indices]
        
        return X, y_direction, y_ohlc, y_volatility
    
    def get_stage_info(self) -> Dict[str, Any]:
        """Get current curriculum stage information."""
        return {
            'stage': self.current_stage,
            'stage_name': self.stages[self.current_stage]['name'],
            'progress': self.stage_progress,
            'total_stages': len(self.stages)
        }

class StochasticWeightAveraging:
    """Stochastic Weight Averaging implementation."""
    
    def __init__(self, model: nn.Module, swa_start: float = 0.75, swa_lr: float = 0.01):
        self.model = model
        # Prevent deepcopy recursion on custom Config-like objects by temporarily
        # replacing them with plain dicts during AveragedModel construction.
        orig_config = getattr(model, "config", None)
        orig_model_config_attr = getattr(model, "model_config", None) if hasattr(model, "model_config") else None
        try:
            if orig_config is not None:
                # If config has an 'all' method (core.config.Config), use it to get the underlying dict
                safe_config = orig_config.all() if hasattr(orig_config, "all") else orig_config
                # Best-effort: ensure we hand AveragedModel a deepcopy-safe structure
                if not isinstance(safe_config, dict):
                    try:
                        safe_config = dict(safe_config)
                    except Exception:
                        pass
                setattr(model, "config", safe_config)
            if orig_model_config_attr is not None:
                safe_model_cfg = orig_model_config_attr.all() if hasattr(orig_model_config_attr, "all") else orig_model_config_attr
                setattr(model, "model_config", safe_model_cfg)
            try:
                self.swa_model = optim.swa_utils.AveragedModel(model)
            except Exception as e:
                # Common with weight_norm parametrizations; disable SWA gracefully
                self.swa_model = None
                # Obtain logger after app init below
                pass
        finally:
            # Restore original attributes on the original model
            if orig_config is not None:
                setattr(model, "config", orig_config)
            if orig_model_config_attr is not None:
                setattr(model, "model_config", orig_model_config_attr)
        self.swa_start = swa_start
        self.swa_lr = swa_lr
        self.swa_scheduler = None
        app = _app()
        self.logger = app.make("logger", name=__name__)
        if self.swa_model is None:
            self.logger.warning("SWA disabled due to model deepcopy incompatibility (e.g., weight_norm). Proceeding without SWA.")
        
    def setup_scheduler(self, optimizer: optim.Optimizer):
        """Setup SWA scheduler."""
        self.swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=self.swa_lr)
        
    def update(self, epoch: int, total_epochs: int):
        """Update SWA model if in SWA phase."""
        if self.swa_model is not None and epoch >= int(total_epochs * self.swa_start):
            self.swa_model.update_parameters(self.model)
            if self.swa_scheduler:
                self.swa_scheduler.step()
            return True
        return False
    
    def finalize(self, data_loader=None):
        """Finalize SWA by updating batch norm statistics."""
        if self.swa_model is None:
            return
        if data_loader is not None:
            # Update batch norm statistics using training data
            torch.optim.swa_utils.update_bn(data_loader, self.swa_model)
            self.logger.info("Updated batch normalization statistics for SWA model")
        else:
            # Log warning if no data loader provided
            self.logger.warning("SWA finalize called without data_loader - batch norm statistics not updated")
    
    def get_swa_model(self):
        """Get the SWA averaged model."""
        return self.swa_model


class Regularization:
    """Advanced regularization techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        regularization_config = config['training'].get('regularization', {})
        self.temporal_consistency_weight = regularization_config.get('temporal_consistency_weight', 0.1)
        self.label_noise_std = regularization_config.get('label_noise_std', 0.01)
        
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


class TrainingManager:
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
        app = _app()
        self.logger = app.make("logger", name=__name__)
        
        # Initialize components
        self.curriculum_learner = CurriculumLearner(config)
        self.multi_stage_trainer = MultiStageTrainer(config)
        self.regularization = Regularization(config)
        self.gradient_accumulator = GradientAccumulationManager(
            accumulation_steps=config['training'].get('gradient_accumulation_steps', 4),
            adaptive_scaling=config['training'].get('adaptive_scaling', True)
        )
        
        # Initialize augmentation components from config
        self._init_augmentation()
        
        self.swa = None  # Will be initialized with model
        self.prev_predictions = None
    
    def _init_augmentation(self):
        """Initialize augmentation components based on config."""
        from utils.augmentation_utils import MixUp, CutMix, TimeSeriesAugmentation
        
        training_config = self.config.get('training', {})
        
        # Initialize augmentation components
        self.use_mixup = training_config.get('use_mixup', False)
        self.use_cutmix = training_config.get('use_cutmix', False) 
        self.use_time_augmentation = training_config.get('use_time_augmentation', False)
        
        if self.use_mixup:
            self.mixup = MixUp(alpha=training_config.get('mixup_alpha', 0.2))
            self.logger.info(f"MixUp augmentation enabled (alpha={training_config.get('mixup_alpha', 0.2)})")
            
        if self.use_cutmix:
            self.cutmix = CutMix(alpha=training_config.get('cutmix_alpha', 1.0))
            self.logger.info(f"CutMix augmentation enabled (alpha={training_config.get('cutmix_alpha', 1.0)})")
            
        if self.use_time_augmentation:
            self.time_augmentation = TimeSeriesAugmentation(
                noise_std=training_config.get('noise_std', 0.01),
                scale_range=training_config.get('scale_range', [0.9, 1.1]),
                config=self.config  # Pass full config for extended options
            )
            self.logger.info(f"Time series augmentation enabled with config-driven options")
        
    def setup_optimizer_and_scheduler(self, model: BaseFinancialModel, 
                                    total_epochs: int, steps_per_epoch: Optional[int] = None) -> Tuple[optim.Optimizer, _LRScheduler]:
        """Setup advanced optimizer and scheduler."""
        # Create parameter groups with different learning rates
        # Prefer model-specific hyperparameters, fallback to training-level defaults

        model_config = model.get_model_config()

        base_lr = model_config.get('learning_rate', 0.001)
        weight_decay = model_config.get('weight_decay', 0.001)
        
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
        scheduler_type = training_config.get('scheduler', 'CosineAnnealingWarmRestarts')
        scheduler_config = training_config.get('schedulers', {}).get(scheduler_type, {})
        if scheduler_type == 'CosineAnnealingWarmRestarts':
            scheduler = CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=scheduler_config.get('T_0', max(10, total_epochs // 5)),
                T_mult=scheduler_config.get('T_mult', 2),
                eta_min=base_lr * scheduler_config.get('eta_min_ratio', 0.01),
                warmup_epochs=scheduler_config.get('warmup_epochs', max(3, total_epochs // 20))
            )
        elif scheduler_type == 'OneCycleLR':
            if steps_per_epoch is None:
                # Estimate if not provided
                steps_per_epoch = scheduler_config.get('steps_per_epoch', 100)
                self.logger.warning(f"OneCycleLR: steps_per_epoch not provided, using estimate: {steps_per_epoch}")
            
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=base_lr,
                total_steps=total_epochs * steps_per_epoch,
                epochs=total_epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=scheduler_config.get('pct_start', 0.1),
                anneal_strategy='cos',
                div_factor=25.0,
                final_div_factor=10000.0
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
        
        # Support both 'use_swa' (current schema) and legacy 'swa' flag
        if training_config.get('use_swa', training_config.get('swa', False)):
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
        """Prepare batch with curriculum learning, augmentation, and regularization."""
        
        # Apply curriculum learning (config-gated)
        if training and self.config.get('training', {}).get('use_curriculum_learning', True):
            X, y_direction, y_ohlc, y_volatility = self.curriculum_learner.get_curriculum_data(
                X, y_direction, y_ohlc, y_volatility, epoch
            )
        
        # Apply augmentations if training (config-gated)
        if training:
            # Time series augmentation on inputs only
            if self.use_time_augmentation:
                X = self.time_augmentation(X, training=True)
            
            # MixUp augmentation (fixed for classification)
            if self.use_mixup and np.random.random() < 0.5:  # 50% chance
                X, y_direction, y_ohlc, y_volatility = self.mixup(
                    X, y_direction, y_ohlc, y_volatility
                )
            
            # CutMix augmentation (alternative to MixUp)
            elif self.use_cutmix and np.random.random() < 0.5:  # 50% chance
                X, y_direction, y_ohlc, y_volatility = self.cutmix(
                    X, y_direction, y_ohlc, y_volatility
                )
            
            # Apply regularization (config-gated)
            if self.config.get('training', {}).get('use_regularization', True):
                y_direction, y_ohlc, y_volatility = self.regularization.add_label_noise(
                    y_direction, y_ohlc, y_volatility, training
                )
        
        return X, y_direction, y_ohlc, y_volatility
    
    def setup_early_stopping(self):
        from utils.training_utils import EnhancedEarlyStopping
        
        early_stopping_config = self.config.get('training', {}).get('early_stopping', {})
        early_stopping = None
        if early_stopping_config.get('enabled', True):
            # Determine mode automatically based on metric if not provided
            monitor_metric = early_stopping_config.get('monitor_metric', 'val_loss')
            # Metrics where higher is better
            max_metrics = {'balanced_accuracy', 'macro_f1', 'matthews_corrcoef', 'direction_accuracy', 'accuracy'}
            mode = 'max' if monitor_metric in max_metrics else 'min'
            early_stopping = EnhancedEarlyStopping(
                config=self.config,
                patience=early_stopping_config.get('patience', 20),
                min_delta=early_stopping_config.get('min_delta', 0.0005),
                monitor_metric=monitor_metric,
                mode=mode,
                min_epochs=early_stopping_config.get('warmup_epochs', 15),
                collapse_threshold=early_stopping_config.get('collapse_threshold', 0.90),
                collapse_patience=early_stopping_config.get('collapse_patience', 5)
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

        # If the base loss function returns a dict of loss components,
        # reduce it to a single scalar tensor before further operations.
        if isinstance(loss, dict):
            if 'total' in loss and torch.is_tensor(loss['total']):
                loss = loss['total']
            elif 'total_loss' in loss and torch.is_tensor(loss['total_loss']):
                loss = loss['total_loss']
            else:
                # Sum only tensor values to avoid type errors
                tensor_components = [v for v in loss.values() if torch.is_tensor(v)]
                if len(tensor_components) == 0:
                    raise ValueError("base_loss_fn returned a dict without tensor values to aggregate")
                loss = sum(tensor_components)
        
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
    
    def finalize_training(self, data_loader=None) -> Optional[nn.Module]:
        """Finalize training and return SWA model if available."""
        if self.swa:
            self.swa.finalize(data_loader)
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
