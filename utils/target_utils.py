"""
Utility functions for target creation and classification.
Centralized logic to ensure consistency across training and prediction.
"""
import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, List, Tuple, Union
import logging


def get_num_classes_for_scheme(scheme: str) -> int:
    """Get the number of classes for a given classification scheme."""
    scheme_to_classes = {
        'binary': 2,      # [down, up]
        'ternary': 3,     # [down, neutral, up] 
        'multi_class': 4  # [strong down, weak down, weak up, strong up]
    }
    return scheme_to_classes.get(scheme, 4)


def get_class_names_for_scheme(scheme: str) -> List[str]:
    """Get class names for a given classification scheme."""
    scheme_to_names = {
        'binary': ['DOWN', 'UP'],
        'ternary': ['DOWN', 'NEUTRAL', 'UP'],
        'multi_class': ['STRONG_DOWN', 'WEAK_DOWN', 'WEAK_UP', 'STRONG_UP']
    }
    return scheme_to_names.get(scheme, ['STRONG_DOWN', 'WEAK_DOWN', 'WEAK_UP', 'STRONG_UP'])


def classify_direction(future_return: float, 
                      threshold: float, 
                      scheme: str, 
                      strong_threshold: float = None,
                      weak_threshold: float = None) -> int:
    """
    Classify direction based on future return with consistent logic.
    
    Args:
        future_return: Future return as percentage (e.g., 0.01 = 1%)
        threshold: Base threshold for classification
        scheme: Classification scheme ('binary', 'ternary', 'multi_class')
        strong_threshold: Strong movement threshold (for multi_class)
        weak_threshold: Weak movement threshold (for multi_class)
        
    Returns:
        Direction class label (int)
    """
    if scheme == 'binary':
        # Binary: down (0) or up (1)
        # Apply threshold to filter out small/neutral moves
        if future_return > threshold:
            return 1  # UP
        elif future_return < -threshold:
            return 0  # DOWN
        else:
            # Small move - assign based on sign to maintain balance
            return 1 if future_return >= 0 else 0
    
    elif scheme == 'ternary':
        # Ternary: down (0), neutral (1), up (2)
        if future_return > threshold:
            return 2  # up
        elif future_return < -threshold:
            return 0  # down
        else:
            return 1  # neutral
    
    elif scheme == 'multi_class':
        # Multi-class with 4 classes: strong down (0), weak down (1), weak up (2), strong up (3)
        if strong_threshold is None:
            strong_threshold = threshold
        if weak_threshold is None:
            weak_threshold = threshold * 0.5
            
        if future_return > strong_threshold:
            return 3  # strong up
        elif future_return > weak_threshold:
            return 2  # weak up
        elif future_return < -strong_threshold:
            return 0  # strong down
        elif future_return < -weak_threshold:
            return 1  # weak down
        else:
            # Neutral returns handling - config driven
            if hasattr(classify_direction, '_config'):
                config = classify_direction._config
                if config.get('labeling', {}).get('strict_neutral', False):
                    # Map true neutral (exactly 0) to weak down, others based on sign
                    if future_return == 0:
                        return 1  # weak down for true zero
                    else:
                        return 2 if future_return > 0 else 1
                else:
                    # Default: map based on sign for better balance
                    return 2 if future_return >= 0 else 1
            else:
                # Fallback to original behavior
                return 2 if future_return >= 0 else 1
    
    else:
        raise ValueError(f"Unknown classification scheme: {scheme}")


def calculate_class_weights(y_direction: np.ndarray, 
                           scheme: str,
                           method: str = 'balanced') -> Dict[int, float]:
    """
    Calculate class weights for handling imbalanced datasets.
    
    Args:
        y_direction: Array of direction labels
        scheme: Classification scheme
        method: Weighting method ('balanced', 'inverse', 'log_inverse')
        
    Returns:
        Dictionary mapping class indices to weights
    """
    from collections import Counter
    
    num_classes = get_num_classes_for_scheme(scheme)
    class_counts = Counter(y_direction)
    
    # Ensure all classes are represented
    for i in range(num_classes):
        if i not in class_counts:
            class_counts[i] = 1  # Avoid division by zero
    
    total_samples = len(y_direction)
    class_weights = {}
    
    if method == 'balanced':
        # sklearn-style balanced weights
        for class_idx in range(num_classes):
            class_weights[class_idx] = total_samples / (num_classes * class_counts[class_idx])
    
    elif method == 'inverse':
        # Inverse frequency
        for class_idx in range(num_classes):
            class_weights[class_idx] = total_samples / class_counts[class_idx]
    
    elif method == 'log_inverse':
        # Log of inverse frequency (smoother)
        import math
        for class_idx in range(num_classes):
            class_weights[class_idx] = math.log(total_samples / class_counts[class_idx])
    
    else:
        raise ValueError(f"Unknown weighting method: {method}")
    
    return class_weights


def get_class_distribution(y_direction: np.ndarray, scheme: str) -> Dict[str, float]:
    """
    Get class distribution statistics.
    
    Args:
        y_direction: Array of direction labels
        scheme: Classification scheme
        
    Returns:
        Dictionary with class distribution information
    """
    from collections import Counter
    
    class_names = get_class_names_for_scheme(scheme)
    class_counts = Counter(y_direction)
    total_samples = len(y_direction)
    
    distribution = {}
    for i, name in enumerate(class_names):
        count = class_counts.get(i, 0)
        percentage = (count / total_samples) * 100
        distribution[name] = {
            'count': count,
            'percentage': percentage
        }
    
    # Calculate imbalance metrics
    counts = [class_counts.get(i, 0) for i in range(len(class_names))]
    if max(counts) > 0:
        imbalance_ratio = max(counts) / max(min(counts), 1)  # Avoid division by zero
    else:
        imbalance_ratio = 1.0
    
    distribution['imbalance_ratio'] = imbalance_ratio
    distribution['total_samples'] = total_samples
    
    return distribution


def detect_class_collapse(predictions: Union[torch.Tensor, np.ndarray], 
                         threshold: float = 0.85) -> Dict[str, Any]:
    """
    Detect if predictions have collapsed to a single dominant class.
    
    Args:
        predictions: Model predictions (logits or probabilities)
        threshold: Threshold for dominant class detection
        
    Returns:
        Dictionary with collapse detection results
    """
    if isinstance(predictions, torch.Tensor):
        if predictions.requires_grad:
            predictions = predictions.detach()
        predictions = predictions.cpu().numpy()
    
    # Convert logits to class predictions
    if predictions.ndim > 1 and predictions.shape[-1] > 1:
        predicted_classes = np.argmax(predictions, axis=-1)
    else:
        predicted_classes = predictions.flatten()
    
    # Calculate class distribution
    unique_classes, counts = np.unique(predicted_classes, return_counts=True)
    total_predictions = len(predicted_classes)
    
    if total_predictions == 0:
        return {
            'collapsed': False,
            'dominant_class': None,
            'dominant_ratio': 0.0,
            'entropy': 0.0,
            'unique_classes': 0
        }
    
    # Find dominant class
    dominant_class_idx = np.argmax(counts)
    dominant_class = unique_classes[dominant_class_idx]
    dominant_ratio = counts[dominant_class_idx] / total_predictions
    
    # Calculate entropy
    probabilities = counts / total_predictions
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-10))
    
    return {
        'collapsed': dominant_ratio > threshold,
        'dominant_class': int(dominant_class),
        'dominant_ratio': float(dominant_ratio),
        'entropy': float(entropy),
        'unique_classes': len(unique_classes),
        'class_distribution': {int(cls): int(count) for cls, count in zip(unique_classes, counts)}
    }


def validate_targets_and_predictions(y_true: Union[torch.Tensor, np.ndarray],
                                   y_pred: Union[torch.Tensor, np.ndarray],
                                   scheme: str) -> Dict[str, Any]:
    """
    Validate that targets and predictions are consistent.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels or logits
        scheme: Classification scheme
        
    Returns:
        Validation results dictionary
    """
    # Fast conversion to numpy with minimal overhead
    if isinstance(y_true, torch.Tensor):
        if y_true.requires_grad:
            y_true = y_true.detach()
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        if y_pred.requires_grad:
            y_pred = y_pred.detach()
        y_pred = y_pred.cpu().numpy()
    
    expected_classes = get_num_classes_for_scheme(scheme)
    
    # Check target labels
    unique_targets = np.unique(y_true)
    target_min, target_max = int(unique_targets.min()), int(unique_targets.max())
    
    # Check prediction shape
    if y_pred.ndim > 1:
        pred_num_classes = y_pred.shape[-1]
        pred_classes = np.arange(pred_num_classes)
    else:
        pred_classes = np.unique(y_pred)
        pred_num_classes = len(pred_classes)
    
    issues = []
    
    # Validate target range (CRITICAL)
    if target_min < 0 or target_max >= expected_classes:
        issues.append(f"Target labels out of range: expected [0, {expected_classes-1}], got [{target_min}, {target_max}]")
    
    # Validate prediction classes (CRITICAL)
    if pred_num_classes != expected_classes:
        issues.append(f"Prediction classes mismatch: expected {expected_classes}, got {pred_num_classes}")
    
    # Don't warn about missing classes in batches - this is normal with small batch sizes
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'target_range': (target_min, target_max),
        'target_classes': len(unique_targets),
        'pred_classes': pred_num_classes,
        'expected_classes': expected_classes
    }


class ClassificationMetrics:
    """Utility class for computing classification metrics."""
    
    @staticmethod
    def compute_metrics(y_true: np.ndarray, 
                       y_pred: np.ndarray, 
                       scheme: str) -> Dict[str, float]:
        """Compute comprehensive classification metrics."""
        from sklearn.metrics import (
            accuracy_score, precision_recall_fscore_support,
            balanced_accuracy_score, matthews_corrcoef,
            confusion_matrix
        )
        
        try:
            # Basic metrics
            accuracy = accuracy_score(y_true, y_pred)
            balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
            
            # Per-class metrics
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, average=None, zero_division=0
            )
            
            # Macro averages
            macro_precision = np.mean(precision)
            macro_recall = np.mean(recall)
            macro_f1 = np.mean(f1)
            
            # Matthews correlation coefficient
            try:
                mcc = matthews_corrcoef(y_true, y_pred)
            except:
                mcc = 0.0
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            
            return {
                'accuracy': float(accuracy),
                'balanced_accuracy': float(balanced_accuracy),
                'macro_precision': float(macro_precision),
                'macro_recall': float(macro_recall),
                'macro_f1': float(macro_f1),
                'matthews_corrcoef': float(mcc),
                'per_class_precision': precision.tolist(),
                'per_class_recall': recall.tolist(),
                'per_class_f1': f1.tolist(),
                'per_class_support': support.tolist(),
                'confusion_matrix': cm.tolist()
            }
            
        except Exception as e:
            logging.warning(f"Error computing classification metrics: {e}")
            return {
                'accuracy': 0.0,
                'balanced_accuracy': 0.0,
                'macro_precision': 0.0,
                'macro_recall': 0.0,
                'macro_f1': 0.0,
                'matthews_corrcoef': 0.0
            }


def log_class_distribution(y_direction: np.ndarray, 
                          scheme: str, 
                          logger: logging.Logger,
                          prefix: str = ""):
    """Log class distribution information."""
    distribution = get_class_distribution(y_direction, scheme)
    class_names = get_class_names_for_scheme(scheme)
    
    logger.info(f"{prefix}Class Distribution:")
    for name in class_names:
        info = distribution[name]
        logger.info(f"  {name}: {info['count']:,} samples ({info['percentage']:.1f}%)")
    
    logger.info(f"  Imbalance Ratio: {distribution['imbalance_ratio']:.2f}")
    
    # Warn about severe imbalance
    if distribution['imbalance_ratio'] > 10:
        logger.warning(f"Severe class imbalance detected (ratio: {distribution['imbalance_ratio']:.2f})")

