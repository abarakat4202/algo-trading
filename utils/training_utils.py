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
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef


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


class ComprehensiveTrainingMonitor:
    """
    Comprehensive training monitor with anti-collapse tracking.
    
    Features:
    - Per-epoch metrics logging (accuracy, balanced accuracy, F1, MCC)
    - Class distribution monitoring
    - Collapse detection and alerting
    - Prediction entropy tracking
    - Moving averages for stability assessment
    - Automatic mitigation triggers
    """
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Tracking state
        self.epoch_metrics = []
        self.collapse_alerts = []
        self.moving_averages = {}
        self.ma_window = 5  # Moving average window
        
        # Anti-collapse thresholds
        self.collapse_threshold = 0.85
        self.entropy_threshold = 0.5  # Minimum normalized entropy
        self.consecutive_collapse_limit = 3
        
        # Direction classification scheme
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = self._get_num_classes()
        
        self.logger.info(f"ComprehensiveTrainingMonitor initialized for {self.direction_scheme} classification ({self.num_classes} classes)")
    
    def _get_num_classes(self) -> int:
        """Get number of classes for the classification scheme."""
        from utils.target_utils import get_num_classes_for_scheme
        return get_num_classes_for_scheme(self.direction_scheme)
    
    def log_epoch_metrics(self, 
                         epoch: int,
                         train_metrics: Dict[str, Any],
                         val_metrics: Dict[str, Any],
                         predictions: torch.Tensor,
                         targets: torch.Tensor,
                         model: nn.Module = None):
        """
        Log comprehensive metrics for an epoch.
        
        Args:
            epoch: Current epoch number
            train_metrics: Training metrics dictionary
            val_metrics: Validation metrics dictionary
            predictions: Model predictions (logits or probabilities)
            targets: Ground truth targets
            model: Model instance (for DirectionHead status)
        """
        # Convert tensors to numpy
        if isinstance(predictions, torch.Tensor):
            if predictions.requires_grad:
                predictions = predictions.detach()
            predictions = predictions.cpu().numpy()
        
        if isinstance(targets, torch.Tensor):
            if targets.requires_grad:
                targets = targets.detach()
            targets = targets.cpu().numpy()
        
        # Get predicted classes
        if predictions.ndim > 1 and predictions.shape[-1] > 1:
            pred_classes = np.argmax(predictions, axis=-1)
            pred_probs = predictions
        else:
            pred_classes = predictions.astype(int)
            pred_probs = None
        
        # Compute comprehensive metrics
        metrics = self._compute_comprehensive_metrics(targets, pred_classes, pred_probs)
        
        # Add basic training/validation metrics
        metrics.update({
            'epoch': epoch,
            'train_loss': train_metrics.get('loss', 0.0),
            'val_loss': val_metrics.get('loss', 0.0),
            'train_accuracy': train_metrics.get('direction_accuracy', 0.0),
            'val_accuracy': val_metrics.get('direction_accuracy', 0.0)
        })
        
        # Get DirectionHead status if available
        if model is not None:
            direction_head = self._find_direction_head(model)
            if direction_head is not None:
                collapse_status = direction_head.get_collapse_status()
                metrics.update({
                    'head_collapse_rate': collapse_status['collapse_rate'],
                    'head_recent_collapse_rate': collapse_status['recent_collapse_rate'],
                    'head_temperature': collapse_status['current_temperature'],
                    'head_training_step': collapse_status['training_step']
                })
        
        # Store metrics
        self.epoch_metrics.append(metrics)
        
        # Update moving averages
        self._update_moving_averages(metrics)
        
        # Check for collapse and log alerts
        self._check_and_log_collapse(epoch, metrics)
        
        # Log comprehensive summary
        self._log_epoch_summary(epoch, metrics)
    
    def _find_direction_head(self, model: nn.Module):
        """Find DirectionHead in model hierarchy."""
        # Check if model has prediction heads
        if hasattr(model, 'prediction_heads') and hasattr(model.prediction_heads, 'direction'):
            return model.prediction_heads.direction
        
        # Check if model has heads attribute
        if hasattr(model, 'heads') and hasattr(model.heads, 'direction'):
            return model.heads.direction
        
        # Search recursively
        for name, module in model.named_modules():
            if 'direction' in name.lower() and hasattr(module, 'get_collapse_status'):
                return module
        
        return None
    
    def _compute_comprehensive_metrics(self, targets: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray = None) -> Dict[str, Any]:
        """Compute comprehensive classification metrics."""
        metrics = {}
        
        try:
            # Basic accuracy
            accuracy = np.mean(targets == predictions)
            metrics['accuracy'] = float(accuracy)
            
            # Balanced accuracy
            balanced_acc = balanced_accuracy_score(targets, predictions)
            metrics['balanced_accuracy'] = float(balanced_acc)
            
            # F1 scores
            f1_macro = f1_score(targets, predictions, average='macro', zero_division=0)
            f1_micro = f1_score(targets, predictions, average='micro', zero_division=0)
            metrics['macro_f1'] = float(f1_macro)
            metrics['micro_f1'] = float(f1_micro)
            
            # Matthews Correlation Coefficient
            mcc = matthews_corrcoef(targets, predictions)
            metrics['matthews_corrcoef'] = float(mcc)
            
            # Class distribution analysis
            unique_targets, target_counts = np.unique(targets, return_counts=True)
            unique_preds, pred_counts = np.unique(predictions, return_counts=True)
            
            # Predicted class ratio (for collapse detection)
            if len(pred_counts) > 0:
                dominant_pred_ratio = np.max(pred_counts) / len(predictions)
                metrics['predicted_class_ratio'] = float(dominant_pred_ratio)
            else:
                metrics['predicted_class_ratio'] = 1.0
            
            # Prediction entropy
            if probabilities is not None:
                # Compute entropy from probabilities
                prob_mean = np.mean(probabilities, axis=0)
                prob_mean = np.clip(prob_mean, 1e-10, 1.0)  # Avoid log(0)
                entropy = -np.sum(prob_mean * np.log(prob_mean))
                max_entropy = np.log(self.num_classes)
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
                metrics['prediction_entropy'] = float(entropy)
                metrics['normalized_entropy'] = float(normalized_entropy)
            else:
                # Compute entropy from class distribution
                if len(pred_counts) > 0:
                    pred_probs = pred_counts / len(predictions)
                    entropy = -np.sum(pred_probs * np.log(pred_probs + 1e-10))
                    max_entropy = np.log(self.num_classes)
                    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
                    metrics['prediction_entropy'] = float(entropy)
                    metrics['normalized_entropy'] = float(normalized_entropy)
                else:
                    metrics['prediction_entropy'] = 0.0
                    metrics['normalized_entropy'] = 0.0
            
            # Class-wise metrics
            for i in range(self.num_classes):
                class_mask = targets == i
                if np.any(class_mask):
                    class_acc = np.mean(predictions[class_mask] == i)
                    metrics[f'class_{i}_accuracy'] = float(class_acc)
                    
                    # Class prediction frequency
                    class_pred_freq = np.mean(predictions == i)
                    metrics[f'class_{i}_pred_frequency'] = float(class_pred_freq)
            
            # Collapse detection
            collapse_info = detect_class_collapse(predictions, self.collapse_threshold)
            metrics.update({
                'is_collapsed': collapse_info['collapsed'],
                'dominant_class': collapse_info['dominant_class'],
                'dominant_ratio': collapse_info['dominant_ratio'],
                'unique_classes_predicted': collapse_info['unique_classes']
            })
            
        except Exception as e:
            self.logger.warning(f"Error computing comprehensive metrics: {e}")
            # Fallback metrics
            metrics.update({
                'accuracy': 0.0,
                'balanced_accuracy': 0.0,
                'macro_f1': 0.0,
                'micro_f1': 0.0,
                'matthews_corrcoef': 0.0,
                'predicted_class_ratio': 1.0,
                'prediction_entropy': 0.0,
                'normalized_entropy': 0.0,
                'is_collapsed': True,
                'dominant_class': 0,
                'dominant_ratio': 1.0,
                'unique_classes_predicted': 1
            })
        
        return metrics
    
    def _update_moving_averages(self, metrics: Dict[str, Any]):
        """Update moving averages for key metrics."""
        key_metrics = ['balanced_accuracy', 'macro_f1', 'matthews_corrcoef', 'predicted_class_ratio', 'normalized_entropy']
        
        for metric in key_metrics:
            if metric in metrics:
                if metric not in self.moving_averages:
                    self.moving_averages[metric] = deque(maxlen=self.ma_window)
                
                self.moving_averages[metric].append(metrics[metric])
                
                # Compute moving average
                if len(self.moving_averages[metric]) > 0:
                    ma_value = np.mean(list(self.moving_averages[metric]))
                    metrics[f'{metric}_ma'] = float(ma_value)
    
    def _check_and_log_collapse(self, epoch: int, metrics: Dict[str, Any]):
        """Check for collapse conditions and log alerts."""
        alerts = []
        
        # Check dominant class ratio
        if metrics.get('predicted_class_ratio', 0.0) > self.collapse_threshold:
            alerts.append(f"Class collapse detected: {metrics['predicted_class_ratio']:.1%} predictions in dominant class {metrics.get('dominant_class', 'unknown')}")
        
        # Check entropy
        if metrics.get('normalized_entropy', 1.0) < self.entropy_threshold:
            alerts.append(f"Low prediction entropy: {metrics['normalized_entropy']:.3f} (threshold: {self.entropy_threshold})")
        
        # Check unique classes
        if metrics.get('unique_classes_predicted', self.num_classes) < self.num_classes:
            missing_classes = self.num_classes - metrics['unique_classes_predicted']
            alerts.append(f"Missing {missing_classes} classes in predictions")
        
        # Check consecutive collapses
        recent_collapses = sum(1 for m in self.epoch_metrics[-self.consecutive_collapse_limit:] if m.get('is_collapsed', False))
        if recent_collapses >= self.consecutive_collapse_limit:
            alerts.append(f"Consecutive collapse detected: {recent_collapses} epochs")
        
        # Log alerts
        if alerts:
            self.collapse_alerts.extend([(epoch, alert) for alert in alerts])
            for alert in alerts:
                self.logger.warning(f"🚨 EPOCH {epoch}: {alert}")
    
    def _log_epoch_summary(self, epoch: int, metrics: Dict[str, Any]):
        """Log comprehensive epoch summary."""
        self.logger.info(f"📊 EPOCH {epoch} METRICS:")
        self.logger.info(f"   Accuracy: {metrics.get('accuracy', 0.0):.4f} | Balanced: {metrics.get('balanced_accuracy', 0.0):.4f}")
        self.logger.info(f"   F1 (Macro): {metrics.get('macro_f1', 0.0):.4f} | MCC: {metrics.get('matthews_corrcoef', 0.0):.4f}")
        self.logger.info(f"   Entropy: {metrics.get('prediction_entropy', 0.0):.3f} (norm: {metrics.get('normalized_entropy', 0.0):.3f})")
        self.logger.info(f"   Dominant Class: {metrics.get('dominant_class', 'N/A')} ({metrics.get('predicted_class_ratio', 0.0):.1%})")
        self.logger.info(f"   Unique Classes: {metrics.get('unique_classes_predicted', 0)}/{self.num_classes}")
        
        # Log DirectionHead status if available
        if 'head_temperature' in metrics:
            self.logger.info(f"   Head Temperature: {metrics['head_temperature']:.2f} | Collapse Rate: {metrics.get('head_collapse_rate', 0.0):.1%}")
        
        # Log moving averages
        if 'balanced_accuracy_ma' in metrics:
            self.logger.info(f"   Moving Averages (5-epoch): Bal.Acc={metrics['balanced_accuracy_ma']:.4f}, F1={metrics.get('macro_f1_ma', 0.0):.4f}")
    
    def get_collapse_summary(self) -> Dict[str, Any]:
        """Get summary of collapse detection results."""
        if not self.epoch_metrics:
            return {'total_epochs': 0, 'collapse_epochs': 0, 'collapse_rate': 0.0}
        
        total_epochs = len(self.epoch_metrics)
        collapse_epochs = sum(1 for m in self.epoch_metrics if m.get('is_collapsed', False))
        
        return {
            'total_epochs': total_epochs,
            'collapse_epochs': collapse_epochs,
            'collapse_rate': collapse_epochs / total_epochs if total_epochs > 0 else 0.0,
            'total_alerts': len(self.collapse_alerts),
            'final_metrics': self.epoch_metrics[-1] if self.epoch_metrics else {},
            'moving_averages': {k: list(v)[-1] if v else 0.0 for k, v in self.moving_averages.items()}
        }

