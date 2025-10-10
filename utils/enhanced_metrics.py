"""
Enhanced metrics tracking for comprehensive monitoring of direction class collapse.
"""
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from collections import defaultdict, deque
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
from pathlib import Path

from utils.target_utils import (
    get_num_classes_for_scheme, 
    get_class_names_for_scheme,
    detect_class_collapse,
    ClassificationMetrics
)


class DirectionMetricsTracker:
    """
    Comprehensive tracker for direction prediction metrics with anti-collapse monitoring.
    """
    
    def __init__(self, config: Dict[str, Any], save_dir: Optional[str] = None):
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        self.class_names = get_class_names_for_scheme(self.direction_scheme)
        
        # Metrics storage
        self.epoch_metrics = []
        self.batch_metrics = deque(maxlen=1000)  # Keep last 1000 batches
        
        # Class distribution tracking
        self.predicted_class_counts = defaultdict(lambda: defaultdict(int))
        self.true_class_counts = defaultdict(lambda: defaultdict(int))
        
        # Collapse detection history
        self.collapse_history = []
        self.entropy_history = []
        
        # Per-class metrics history
        self.per_class_metrics = defaultdict(list)
        
        # Save directory
        self.save_dir = Path(save_dir) if save_dir else Path("outputs/metrics")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Logger
        self.logger = logging.getLogger(__name__)
        
        # Metrics computer
        self.metrics_computer = ClassificationMetrics()
        
    def log_batch(self, 
                  predictions: torch.Tensor,
                  targets: torch.Tensor,
                  loss: float,
                  epoch: int,
                  batch_idx: int):
        """Log metrics for a single batch."""
        with torch.no_grad():
            # Get predicted classes
            pred_classes = torch.argmax(predictions, dim=-1)
            
            # Update class counts
            for i in range(self.num_classes):
                pred_count = (pred_classes == i).sum().item()
                true_count = (targets == i).sum().item()
                self.predicted_class_counts[epoch][i] += pred_count
                self.true_class_counts[epoch][i] += true_count
            
            # Calculate batch accuracy
            accuracy = (pred_classes == targets).float().mean().item()
            
            # Store batch metrics
            batch_metric = {
                'epoch': epoch,
                'batch_idx': batch_idx,
                'loss': loss,
                'accuracy': accuracy,
                'timestamp': datetime.now()
            }
            self.batch_metrics.append(batch_metric)
    
    def log_epoch(self,
                  epoch: int,
                  train_metrics: Dict[str, float],
                  val_metrics: Dict[str, float],
                  val_predictions: Optional[torch.Tensor] = None,
                  val_targets: Optional[torch.Tensor] = None):
        """Log comprehensive metrics for an epoch."""
        epoch_data = {
            'epoch': epoch,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'timestamp': datetime.now()
        }
        
        if val_predictions is not None and val_targets is not None:
            # Ensure tensors are on CPU
            val_predictions = val_predictions.cpu()
            val_targets = val_targets.cpu()
            
            # Get predicted classes
            pred_classes = torch.argmax(val_predictions, dim=-1).numpy()
            true_classes = val_targets.numpy()
            
            # Compute comprehensive metrics
            metrics = self.metrics_computer.compute_metrics(
                true_classes, pred_classes, self.direction_scheme
            )
            
            # Add to epoch data
            epoch_data['classification_metrics'] = metrics
            
            # Per-class metrics
            for i, class_name in enumerate(self.class_names):
                # Handle both list and dict formats
                per_class_precision = metrics.get('per_class_precision', [])
                per_class_recall = metrics.get('per_class_recall', [])
                per_class_f1 = metrics.get('per_class_f1', [])
                
                if isinstance(per_class_precision, list) and i < len(per_class_precision):
                    self.per_class_metrics[f'{class_name}_precision'].append(per_class_precision[i])
                else:
                    self.per_class_metrics[f'{class_name}_precision'].append(0.0)
                    
                if isinstance(per_class_recall, list) and i < len(per_class_recall):
                    self.per_class_metrics[f'{class_name}_recall'].append(per_class_recall[i])
                else:
                    self.per_class_metrics[f'{class_name}_recall'].append(0.0)
                    
                if isinstance(per_class_f1, list) and i < len(per_class_f1):
                    self.per_class_metrics[f'{class_name}_f1'].append(per_class_f1[i])
                else:
                    self.per_class_metrics[f'{class_name}_f1'].append(0.0)
            
            # Collapse detection
            collapse_info = detect_class_collapse(val_predictions, threshold=0.75)
            epoch_data['collapse_info'] = collapse_info
            self.collapse_history.append({
                'epoch': epoch,
                'collapsed': collapse_info['collapsed'],
                'dominant_ratio': collapse_info['dominant_ratio'],
                'entropy': collapse_info['entropy']
            })
            
            # Prediction entropy
            probs = torch.softmax(val_predictions, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean().item()
            self.entropy_history.append({'epoch': epoch, 'entropy': entropy})
            
            # Class distribution
            pred_dist = np.bincount(pred_classes, minlength=self.num_classes)
            true_dist = np.bincount(true_classes, minlength=self.num_classes)
            epoch_data['predicted_distribution'] = pred_dist.tolist()
            epoch_data['true_distribution'] = true_dist.tolist()
            
            # Log detailed information
            self._log_epoch_summary(epoch, metrics, collapse_info, pred_dist, true_dist)
            
        self.epoch_metrics.append(epoch_data)
        
        # Save metrics periodically
        if epoch % 10 == 0:
            self.save_metrics()
    
    def _log_epoch_summary(self, 
                          epoch: int,
                          metrics: Dict[str, Any],
                          collapse_info: Dict[str, Any],
                          pred_dist: np.ndarray,
                          true_dist: np.ndarray):
        """Log detailed epoch summary."""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"EPOCH {epoch} DIRECTION METRICS SUMMARY")
        self.logger.info(f"{'='*80}")
        
        # Overall metrics
        self.logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        self.logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")
        self.logger.info(f"MCC: {metrics['matthews_corrcoef']:.4f}")
        
        # Per-class performance
        self.logger.info("\nPer-Class Metrics:")
        per_class_precision = metrics.get('per_class_precision', [])
        per_class_recall = metrics.get('per_class_recall', [])
        per_class_f1 = metrics.get('per_class_f1', [])
        
        for i, class_name in enumerate(self.class_names):
            if isinstance(per_class_precision, list) and i < len(per_class_precision):
                precision = per_class_precision[i]
            else:
                precision = 0.0
                
            if isinstance(per_class_recall, list) and i < len(per_class_recall):
                recall = per_class_recall[i]
            else:
                recall = 0.0
                
            if isinstance(per_class_f1, list) and i < len(per_class_f1):
                f1 = per_class_f1[i]
            else:
                f1 = 0.0
                
            self.logger.info(f"  {class_name}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
        
        # Class distribution
        self.logger.info("\nClass Distribution:")
        self.logger.info(f"  Predicted: {self._format_distribution(pred_dist)}")
        self.logger.info(f"  True:      {self._format_distribution(true_dist)}")
        
        # Collapse warning
        if collapse_info['collapsed']:
            self.logger.warning(
                f"\n⚠️  CLASS COLLAPSE DETECTED! "
                f"Class {collapse_info['dominant_class']} has {collapse_info['dominant_ratio']:.1%} predictions"
            )
        else:
            self.logger.info(
                f"\n✅ No collapse detected. Entropy: {collapse_info['entropy']:.3f}, "
                f"Max class ratio: {collapse_info['dominant_ratio']:.1%}"
            )
        
        self.logger.info(f"{'='*80}\n")
    
    def _format_distribution(self, dist: np.ndarray) -> str:
        """Format class distribution for logging."""
        total = dist.sum()
        if total == 0:
            return "No predictions"
        
        parts = []
        for i, count in enumerate(dist):
            pct = (count / total) * 100
            parts.append(f"{self.class_names[i]}={count}({pct:.1f}%)")
        
        return ", ".join(parts)
    
    def plot_metrics(self, save: bool = True):
        """Generate comprehensive metric plots."""
        if not self.epoch_metrics:
            return
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 2, figsize=(15, 18))
        fig.suptitle('Direction Prediction Metrics Analysis', fontsize=16)
        
        epochs = [m['epoch'] for m in self.epoch_metrics]
        
        # 1. Accuracy metrics over time
        ax = axes[0, 0]
        if 'classification_metrics' in self.epoch_metrics[-1]:
            accuracies = [m['classification_metrics']['accuracy'] for m in self.epoch_metrics 
                         if 'classification_metrics' in m]
            balanced_accs = [m['classification_metrics']['balanced_accuracy'] for m in self.epoch_metrics 
                           if 'classification_metrics' in m]
            ax.plot(epochs[:len(accuracies)], accuracies, label='Accuracy', marker='o')
            ax.plot(epochs[:len(balanced_accs)], balanced_accs, label='Balanced Accuracy', marker='s')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Score')
            ax.set_title('Accuracy Metrics')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. F1 scores per class
        ax = axes[0, 1]
        for class_name in self.class_names:
            key = f'{class_name}_f1'
            if key in self.per_class_metrics:
                ax.plot(epochs[:len(self.per_class_metrics[key])], 
                       self.per_class_metrics[key], 
                       label=class_name, marker='o')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('F1 Score')
        ax.set_title('Per-Class F1 Scores')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Prediction entropy
        ax = axes[1, 0]
        if self.entropy_history:
            entropies = [h['entropy'] for h in self.entropy_history]
            entropy_epochs = [h['epoch'] for h in self.entropy_history]
            ax.plot(entropy_epochs, entropies, 'g-', marker='o')
            ax.axhline(y=np.log(self.num_classes), color='r', linestyle='--', 
                      label=f'Max entropy ({np.log(self.num_classes):.3f})')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Entropy')
            ax.set_title('Prediction Entropy (Higher = More Diverse)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 4. Collapse detection history
        ax = axes[1, 1]
        if self.collapse_history:
            dominant_ratios = [h['dominant_ratio'] for h in self.collapse_history]
            collapse_epochs = [h['epoch'] for h in self.collapse_history]
            colors = ['red' if h['collapsed'] else 'green' for h in self.collapse_history]
            ax.scatter(collapse_epochs, dominant_ratios, c=colors, s=50)
            ax.axhline(y=0.75, color='orange', linestyle='--', label='Collapse threshold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Dominant Class Ratio')
            ax.set_title('Class Collapse Detection')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 5. Class distribution heatmap
        ax = axes[2, 0]
        if self.epoch_metrics and 'predicted_distribution' in self.epoch_metrics[-1]:
            # Get last N epochs
            n_epochs_show = min(20, len(self.epoch_metrics))
            dist_data = []
            epoch_labels = []
            
            for m in self.epoch_metrics[-n_epochs_show:]:
                if 'predicted_distribution' in m:
                    dist = np.array(m['predicted_distribution'])
                    dist_pct = (dist / dist.sum()) * 100 if dist.sum() > 0 else dist
                    dist_data.append(dist_pct)
                    epoch_labels.append(m['epoch'])
            
            if dist_data:
                dist_array = np.array(dist_data).T
                sns.heatmap(dist_array, ax=ax, cmap='YlOrRd', 
                           xticklabels=epoch_labels,
                           yticklabels=self.class_names,
                           annot=True, fmt='.1f', cbar_kws={'label': 'Percentage'})
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Class')
                ax.set_title('Predicted Class Distribution (%)')
        
        # 6. Confusion matrix for latest epoch
        ax = axes[2, 1]
        if self.epoch_metrics and 'classification_metrics' in self.epoch_metrics[-1]:
            cm = self.epoch_metrics[-1]['classification_metrics'].get('confusion_matrix')
            if cm is not None and isinstance(cm, np.ndarray):
                # Normalize confusion matrix
                cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
                sns.heatmap(cm_normalized, ax=ax, cmap='Blues',
                           xticklabels=self.class_names,
                           yticklabels=self.class_names,
                           annot=True, fmt='.2f')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('True')
                ax.set_title(f'Confusion Matrix (Epoch {self.epoch_metrics[-1]["epoch"]})')
        
        plt.tight_layout()
        
        if save:
            plot_path = self.save_dir / f'direction_metrics_epoch_{epochs[-1]}.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"Saved metrics plot to {plot_path}")
        
        plt.close()
    
    def save_metrics(self):
        """Save metrics to JSON file."""
        metrics_data = {
            'config': {
                'direction_scheme': self.direction_scheme,
                'num_classes': self.num_classes,
                'class_names': self.class_names
            },
            'epoch_metrics': self.epoch_metrics,
            'collapse_history': self.collapse_history,
            'entropy_history': self.entropy_history,
            'per_class_metrics': dict(self.per_class_metrics)
        }
        
        # Save to JSON
        json_path = self.save_dir / 'direction_metrics.json'
        with open(json_path, 'w') as f:
            json.dump(metrics_data, f, indent=2, default=str)
        
        # Generate plots
        self.plot_metrics()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of current metrics."""
        if not self.epoch_metrics:
            return {}
        
        latest = self.epoch_metrics[-1]
        summary = {
            'epoch': latest['epoch'],
            'metrics': latest.get('classification_metrics', {}),
            'collapse_detected': False,
            'entropy': 0.0
        }
        
        if self.collapse_history:
            latest_collapse = self.collapse_history[-1]
            summary['collapse_detected'] = latest_collapse['collapsed']
            summary['dominant_ratio'] = latest_collapse['dominant_ratio']
        
        if self.entropy_history:
            summary['entropy'] = self.entropy_history[-1]['entropy']
        
        return summary


def create_direction_metrics_tracker(config: Dict[str, Any], 
                                   save_dir: Optional[str] = None) -> DirectionMetricsTracker:
    """Factory function to create metrics tracker."""
    return DirectionMetricsTracker(config, save_dir)