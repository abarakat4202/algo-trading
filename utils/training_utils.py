"""
Utility functions for enhanced training with collapse detection.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, List, Optional, Union
import logging
from collections import deque
from utils.target_utils import detect_class_collapse, ClassificationMetrics
from utils.logging import setup_logging


class EnhancedEarlyStopping:
    """
    Enhanced early stopping with class collapse detection.
    
    Features:
    - Traditional metric-based early stopping
    - Class collapse detection and prevention
    - Multiple metric monitoring
    - Configurable patience and thresholds
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 patience: int = 20,
                 min_delta: float = 0.0005,
                 monitor_metric: str = 'val_loss',
                 mode: str = 'min',
                 min_epochs: int = 15,
                 collapse_threshold: float = 0.85,
                 collapse_patience: int = 5):
        """
        Initialize enhanced early stopping.
        
        Args:
            config: System configuration
            patience: Epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            monitor_metric: Metric to monitor for early stopping
            mode: 'min' or 'max' for the monitor metric
            min_epochs: Minimum epochs before early stopping can trigger
            collapse_threshold: Threshold for detecting class collapse
            collapse_patience: Epochs to wait before stopping due to collapse
        """
        self.config = config
        self.patience = patience
        self.min_delta = min_delta
        self.monitor_metric = monitor_metric
        self.mode = mode
        self.min_epochs = min_epochs
        self.collapse_threshold = collapse_threshold
        self.collapse_patience = collapse_patience
        
        # State tracking
        self.best_score = None
        self.epochs_without_improvement = 0
        self.epochs_with_collapse = 0
        self.best_epoch = -1
        self.should_stop = False
        
        # Collapse detection history
        self.collapse_history = deque(maxlen=10)
        
        # Direction classification info
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        
        self.logger = setup_logging(config['logging'], __name__)
        
        self.logger.info(f"EnhancedEarlyStopping initialized:")
        self.logger.info(f"  Monitor: {monitor_metric} ({mode})")
        self.logger.info(f"  Patience: {patience} epochs")
        self.logger.info(f"  Collapse threshold: {collapse_threshold}")
        self.logger.info(f"  Collapse patience: {collapse_patience} epochs")
        
    def __call__(self, 
                 metrics: Dict[str, float], 
                 predictions: Optional[torch.Tensor] = None,
                 epoch: int = 0) -> bool:
        """
        Check if training should stop.
        
        Args:
            metrics: Dictionary of validation metrics
            predictions: Model predictions for collapse detection
            epoch: Current epoch number
            
        Returns:
            True if training should stop, False otherwise
        """
        # Don't stop before minimum epochs
        if epoch < self.min_epochs:
            return False
        
        # Get current score
        current_score = metrics.get(self.monitor_metric)
        if current_score is None:
            self.logger.warning(f"Monitor metric '{self.monitor_metric}' not found in metrics")
            return False
        
        # Check for improvement in main metric
        improved = False
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            improved = True
        else:
            if self.mode == 'min':
                if current_score < self.best_score - self.min_delta:
                    self.best_score = current_score
                    self.best_epoch = epoch
                    improved = True
            else:  # mode == 'max'
                if current_score > self.best_score + self.min_delta:
                    self.best_score = current_score
                    self.best_epoch = epoch
                    improved = True
        
        # Update improvement counter
        if improved:
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        
        # Check for class collapse
        collapsed = False
        if predictions is not None:
            collapse_info = detect_class_collapse(predictions, self.collapse_threshold)
            collapsed = collapse_info['collapsed']
            
            # Store collapse information
            self.collapse_history.append({
                'epoch': epoch,
                'collapsed': collapsed,
                'dominant_ratio': collapse_info['dominant_ratio'],
                'entropy': collapse_info['entropy'],
                'unique_classes': collapse_info['unique_classes']
            })
            
            if collapsed:
                self.epochs_with_collapse += 1
                self.logger.warning(
                    f"Epoch {epoch}: Class collapse detected! "
                    f"Dominant class ratio: {collapse_info['dominant_ratio']:.1%}, "
                    f"Entropy: {collapse_info['entropy']:.3f}"
                )
            else:
                self.epochs_with_collapse = 0  # Reset collapse counter
        
        # Decision logic
        stop_due_to_metric = self.epochs_without_improvement >= self.patience
        stop_due_to_collapse = self.epochs_with_collapse >= self.collapse_patience
        
        if stop_due_to_collapse:
            self.logger.error(
                f"Stopping training due to persistent class collapse "
                f"({self.epochs_with_collapse}/{self.collapse_patience} epochs)"
            )
            self.should_stop = True
            return True
        
        if stop_due_to_metric:
            self.logger.info(
                f"Stopping training due to no improvement in {self.monitor_metric} "
                f"for {self.epochs_without_improvement} epochs"
            )
            self.should_stop = True
            return True
        
        return False
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of early stopping state."""
        return {
            'best_score': self.best_score,
            'best_epoch': self.best_epoch,
            'epochs_without_improvement': self.epochs_without_improvement,
            'epochs_with_collapse': self.epochs_with_collapse,
            'should_stop': self.should_stop,
            'collapse_history': list(self.collapse_history)
        }


class TrainingMonitor:
    """
    Monitor training progress with advanced metrics and diagnostics.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        
        # Metrics tracking
        self.epoch_metrics = []
        self.batch_metrics = []
        
        # Classification metrics computer
        self.metrics_computer = ClassificationMetrics()
        
        self.logger = logging.getLogger(__name__)
    
    def log_epoch_metrics(self, 
                         epoch: int,
                         train_metrics: Dict[str, float],
                         val_metrics: Dict[str, float],
                         predictions: Optional[torch.Tensor] = None,
                         targets: Optional[torch.Tensor] = None):
        """Log comprehensive epoch metrics."""
        
        # Basic metrics
        epoch_data = {
            'epoch': epoch,
            'train_loss': train_metrics.get('loss', 0.0),
            'val_loss': val_metrics.get('loss', 0.0),
            'val_accuracy': val_metrics.get('direction_accuracy', 0.0)
        }
        
        # Classification metrics
        if predictions is not None and targets is not None:
            if isinstance(predictions, torch.Tensor):
                pred_classes = torch.argmax(predictions, dim=-1).detach().cpu().numpy()
            else:
                pred_classes = predictions
            
            if isinstance(targets, torch.Tensor):
                true_classes = targets.detach().cpu().numpy()
            else:
                true_classes = targets
            
            # Compute detailed classification metrics
            class_metrics = self.metrics_computer.compute_metrics(
                true_classes, pred_classes, self.direction_scheme
            )
            
            epoch_data.update({
                'balanced_accuracy': class_metrics['balanced_accuracy'],
                'macro_f1': class_metrics['macro_f1'],
                'macro_precision': class_metrics['macro_precision'],
                'macro_recall': class_metrics['macro_recall'],
                'matthews_corrcoef': class_metrics['matthews_corrcoef']
            })
            
            # Collapse detection
            collapse_info = detect_class_collapse(predictions, threshold=0.85)
            epoch_data.update({
                'prediction_entropy': collapse_info['entropy'],
                'unique_predictions': collapse_info['unique_classes'],
                'dominant_class_ratio': collapse_info['dominant_ratio'],
                'collapsed': collapse_info['collapsed']
            })
        
        # Store metrics
        self.epoch_metrics.append(epoch_data)
        
        # Log key metrics
        self.logger.info(f"Epoch {epoch} Metrics:")
        self.logger.info(f"  Train Loss: {epoch_data['train_loss']:.4f}")
        self.logger.info(f"  Val Loss: {epoch_data['val_loss']:.4f}")
        self.logger.info(f"  Val Accuracy: {epoch_data['val_accuracy']:.4f}")
        
        if 'balanced_accuracy' in epoch_data:
            self.logger.info(f"  Balanced Accuracy: {epoch_data['balanced_accuracy']:.4f}")
            self.logger.info(f"  Macro F1: {epoch_data['macro_f1']:.4f}")
            self.logger.info(f"  Matthews CC: {epoch_data['matthews_corrcoef']:.4f}")
            self.logger.info(f"  Prediction Entropy: {epoch_data['prediction_entropy']:.3f}")
            
            if epoch_data['collapsed']:
                self.logger.warning(f"  ⚠️  Class collapse detected!")
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary."""
        if not self.epoch_metrics:
            return {}
        
        # Find best epoch by different metrics
        best_val_loss_epoch = min(self.epoch_metrics, key=lambda x: x['val_loss'])
        best_accuracy_epoch = max(self.epoch_metrics, key=lambda x: x['val_accuracy'])
        
        summary = {
            'total_epochs': len(self.epoch_metrics),
            'best_val_loss': {
                'epoch': best_val_loss_epoch['epoch'],
                'loss': best_val_loss_epoch['val_loss'],
                'accuracy': best_val_loss_epoch['val_accuracy']
            },
            'best_accuracy': {
                'epoch': best_accuracy_epoch['epoch'],
                'accuracy': best_accuracy_epoch['val_accuracy'],
                'loss': best_accuracy_epoch['val_loss']
            }
        }
        
        # Add collapse statistics
        collapsed_epochs = [m for m in self.epoch_metrics if m.get('collapsed', False)]
        summary['collapse_statistics'] = {
            'total_collapsed_epochs': len(collapsed_epochs),
            'collapse_rate': len(collapsed_epochs) / len(self.epoch_metrics),
            'first_collapse_epoch': collapsed_epochs[0]['epoch'] if collapsed_epochs else None
        }
        
        # Final epoch metrics
        final_metrics = self.epoch_metrics[-1]
        summary['final_metrics'] = {
            'val_loss': final_metrics['val_loss'],
            'val_accuracy': final_metrics['val_accuracy'],
            'balanced_accuracy': final_metrics.get('balanced_accuracy', 0.0),
            'macro_f1': final_metrics.get('macro_f1', 0.0),
            'prediction_entropy': final_metrics.get('prediction_entropy', 0.0)
        }
        
        return summary


def ensure_model_mode(model: nn.Module, training: bool):
    """
    Ensure model is in correct mode with proper dropout/batchnorm behavior.
    
    Args:
        model: PyTorch model
        training: Whether model should be in training mode
    """
    if training:
        model.train()
        # Ensure all modules are in training mode
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                module.train()
    else:
        model.eval()
        # Ensure all modules are in eval mode
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                module.eval()


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute the norm of gradients for monitoring."""
    total_norm = 0.0
    param_count = 0
    
    for param in model.parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            param_count += 1
    
    if param_count > 0:
        total_norm = total_norm ** (1. / 2)
    
    return total_norm


def log_model_summary(model: nn.Module, logger: logging.Logger):
    """Log model architecture summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info("Model Summary:")
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info(f"  Non-trainable parameters: {total_params - trainable_params:,}")
    
    # Log model structure
    logger.info("Model Structure:")
    for name, module in model.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        logger.info(f"  {name}: {type(module).__name__} ({param_count:,} params)")

