"""
Utility functions for loss computation and class balancing.
Centralized logic to ensure consistent loss calculation across models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Union
import numpy as np
import logging
from utils.target_utils import (
    get_num_classes_for_scheme, calculate_class_weights, 
    detect_class_collapse, validate_targets_and_predictions
)


class BalancedCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss with automatic class balancing.
    
    Features:
    - Automatic class weight calculation
    - Support for different weighting methods
    - Collapse detection and warnings
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 class_weights: Optional[torch.Tensor] = None,
                 weight_method: str = 'balanced'):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        self.weight_method = weight_method
        
        # Initialize with provided weights or uniform weights (will be updated on first batch)
        if class_weights is None:
            # Start with uniform weights - will be updated with real data on first forward pass
            class_weights = torch.ones(self.num_classes)
            self.logger = logging.getLogger(__name__)
            self.logger.info(f"Initialized BalancedCrossEntropyLoss with uniform weights (will auto-update from data)")
        else:
            self.logger = logging.getLogger(__name__)
            
        self.register_buffer('class_weights', class_weights)
        
        # Collapse detection threshold
        self.collapse_threshold = 0.85
        
    def update_class_weights(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Update class weights based on current batch or dataset."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Calculate weights
        weight_dict = calculate_class_weights(y_true, self.direction_scheme, self.weight_method)
        
        # Convert to tensor
        weights = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            weights[i] = weight_dict.get(i, 1.0)
        
        # Move to same device as model
        if hasattr(self, 'class_weights') and self.class_weights is not None:
            weights = weights.to(self.class_weights.device)
        
        self.register_buffer('class_weights', weights)
        
        # Log weight update
        weights_str = ", ".join([f"{w:.3f}" for w in weights.tolist()])
        self.logger.info(f"⚖️  Updated class weights: [{weights_str}]")
        
    def forward(self, 
                predictions: torch.Tensor, 
                targets: torch.Tensor,
                update_weights: bool = False) -> torch.Tensor:
        """
        Forward pass with automatic class balancing.
        
        Args:
            predictions: Model predictions (logits) of shape (batch_size, num_classes)
            targets: Ground truth labels of shape (batch_size,)
            update_weights: Whether to update class weights based on current batch
            
        Returns:
            Balanced cross-entropy loss
        """
        # Validate inputs
        validation = validate_targets_and_predictions(targets, predictions, self.direction_scheme)
        if not validation['valid']:
            self.logger.warning(f"Loss validation issues: {validation['issues']}")
        
        # Ensure targets are long tensor
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Update class weights if requested
        if update_weights:
            self.update_class_weights(targets)
        
        # Detect collapse
        collapse_info = detect_class_collapse(predictions, self.collapse_threshold)
        # if collapse_info['collapsed']:
        #     self.logger.warning(
        #         f"Class collapse detected! Dominant class {collapse_info['dominant_class']} "
        #         f"has {collapse_info['dominant_ratio']:.1%} of predictions"
        #     )
        
        # Compute loss with class weights (ensure class_weights is on same device as predictions)
        class_weights = self.class_weights.to(predictions.device) if self.class_weights is not None else None
        loss = F.cross_entropy(predictions, targets, weight=class_weights, reduction='mean')
        
        return loss


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-class classification with severe class imbalance.
    
    Better than Focal Loss for:
    - Severe class imbalance (e.g., 1:100 ratio)
    - When you want to focus on hard negatives
    - Multi-label or multi-class problems
    
    Key differences from Focal Loss:
    - Separate gamma for positive and negative examples
    - Probability margin clipping for stability
    - Asymmetric focusing on hard examples
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 gamma_neg: float = 4.0,
                 gamma_pos: float = 1.0,
                 clip: float = 0.05,
                 reduction: str = 'mean',
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        self.gamma_neg = gamma_neg  # Focus on hard negatives
        self.gamma_pos = gamma_pos  # Less focus on hard positives
        self.clip = clip  # Probability margin clipping
        self.reduction = reduction
        
        # Initialize class weights
        if class_weights is None:
            class_weights = torch.ones(self.num_classes)
        self.register_buffer('class_weights', class_weights)
        
        self.collapse_threshold = 0.85
        self.logger = logging.getLogger(__name__)
        
    def update_class_weights(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Update class weights based on current batch or dataset."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Calculate weights
        weight_dict = calculate_class_weights(y_true, self.direction_scheme, 'balanced')
        
        # Convert to tensor
        weights = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            weights[i] = weight_dict.get(i, 1.0)
        
        # Move to same device as model
        if hasattr(self, 'class_weights') and self.class_weights is not None:
            weights = weights.to(self.class_weights.device)
        
        self.register_buffer('class_weights', weights)
        
        # Log weight update
        weights_str = ", ".join([f"{w:.3f}" for w in weights.tolist()])
        self.logger.info(f"⚖️  AsymmetricLoss - Updated class weights: [{weights_str}]")
        
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                update_weights: bool = False) -> torch.Tensor:
        """
        Forward pass of Asymmetric Loss.
        
        Args:
            predictions: Model predictions (logits) of shape (batch_size, num_classes)
            targets: Ground truth labels of shape (batch_size,)
            update_weights: Unused (for API compatibility)
            
        Returns:
            Asymmetric loss value
        """
        # Ensure targets are long tensor
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Convert logits to probabilities
        probs = torch.softmax(predictions, dim=-1)
        
        # Create one-hot encoding for targets
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        
        # Probability margin clipping for numerical stability
        probs = torch.clamp(probs, min=self.clip, max=1.0 - self.clip)
        
        # Asymmetric focusing:
        # - For positive classes (target=1): use gamma_pos
        # - For negative classes (target=0): use gamma_neg (typically higher)
        
        # Positive part (where target=1)
        xs_pos = probs
        xs_neg = 1.0 - probs
        
        # Asymmetric clipping
        if self.clip is not None and self.clip > 0:
            xs_neg = xs_neg + self.clip
            xs_neg = torch.clamp(xs_neg, max=1.0)
        
        # Basic cross entropy
        los = targets_one_hot * torch.log(xs_pos)
        los = los + (1 - targets_one_hot) * torch.log(xs_neg)
        
        # Asymmetric focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            # Positive focusing (less aggressive)
            pt_pos = xs_pos * targets_one_hot
            # Negative focusing (more aggressive for hard negatives)
            pt_neg = xs_neg * (1 - targets_one_hot)
            
            asymmetric_w = torch.pow(1 - pt_pos - pt_neg, 
                                     self.gamma_pos * targets_one_hot + 
                                     self.gamma_neg * (1 - targets_one_hot))
            los = asymmetric_w * los
        
        loss = -los.sum(dim=-1)
        
        # Apply class weights to each sample based on its target class
        if self.class_weights is not None:
            class_weights = self.class_weights.to(loss.device)
            weights_per_sample = class_weights[targets]
            loss = loss * weights_per_sample
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Features:
    - Automatic class weight integration
    - Configurable focus parameters
    - Collapse detection
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 alpha: Optional[Union[float, torch.Tensor]] = None,
                 gamma: float = 2.0,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        # Alpha (class weights)
        if alpha is None:
            # Use balanced weights by default
            alpha = 1.0
        
        if isinstance(alpha, (float, int)):
            self.alpha = torch.ones(self.num_classes) * alpha
        else:
            self.alpha = alpha
            
        self.register_buffer('alpha_tensor', self.alpha)
        
        self.gamma = gamma
        self.reduction = reduction
        self.collapse_threshold = 0.85
        self.logger = logging.getLogger(__name__)
        
    def update_alpha(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Update alpha values based on class distribution."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Calculate weights
        weight_dict = calculate_class_weights(y_true, self.direction_scheme, 'balanced')
        
        # Convert to tensor
        alpha = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            alpha[i] = weight_dict.get(i, 1.0)
        
        # Normalize alpha values
        alpha = alpha / alpha.sum() * self.num_classes
        
        # Move to same device
        if hasattr(self, 'alpha_tensor') and self.alpha_tensor is not None:
            alpha = alpha.to(self.alpha_tensor.device)
        
        self.register_buffer('alpha_tensor', alpha)
        
    def forward(self, 
                predictions: torch.Tensor, 
                targets: torch.Tensor,
                update_alpha: bool = False) -> torch.Tensor:
        """
        Forward pass of Focal Loss.
        
        Args:
            predictions: Model predictions (logits)
            targets: Ground truth labels
            update_alpha: Whether to update alpha based on current batch
            
        Returns:
            Focal loss value
        """
        # Ensure targets are long tensor
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Update alpha if requested
        if update_alpha:
            self.update_alpha(targets)
        
        # Detect collapse
        collapse_info = detect_class_collapse(predictions, self.collapse_threshold)
        # if collapse_info['collapsed']:
        #     self.logger.warning(
        #         f"Focal Loss - Class collapse detected! Dominant class {collapse_info['dominant_class']} "
        #         f"has {collapse_info['dominant_ratio']:.1%} of predictions"
        #     )
        
        # Compute cross entropy
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')
        
        # Compute p_t
        pt = torch.exp(-ce_loss)
        
        # Get alpha for each sample (ensure alpha_tensor is on same device as targets)
        alpha_tensor = self.alpha_tensor.to(targets.device)
        alpha_t = alpha_tensor.gather(0, targets)
        
        # Compute focal loss
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class ClassBalancedFocalLoss(nn.Module):
    """
    Focal Loss with Class-Balanced reweighting using effective number of samples.
    
    Paper: "Class-Balanced Loss Based on Effective Number of Samples" (CVPR 2019)
    
    Key Innovation:
    - Uses effective number of samples: E_n = (1 - β^n) / (1 - β)
    - Class weight: w_i = (1 - β) / (1 - β^n_i)
    - β controls re-weighting curve (0.99, 0.999, 0.9999)
    
    Better than standard Focal Loss when:
    - Extreme class imbalance (1:1000+)
    - Many samples from dominant class
    - Need to prevent overfitting to frequent classes
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 beta: float = 0.9999,
                 gamma: float = 2.0,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        self.beta = beta
        self.gamma = gamma
        self.reduction = reduction
        
        # Will be computed from data
        self.register_buffer('class_weights', torch.ones(self.num_classes))
        self.logger = logging.getLogger(__name__)
        
    def update_class_weights(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Compute class-balanced weights using effective number of samples."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Count samples per class
        unique, counts = np.unique(y_true, return_counts=True)
        n_samples = {int(cls): int(cnt) for cls, cnt in zip(unique, counts)}
        
        # Compute effective number and class-balanced weights
        weights = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            n_i = n_samples.get(i, 1)  # Avoid division by zero
            # Effective number: (1 - β^n) / (1 - β)
            effective_num = (1.0 - self.beta ** n_i) / (1.0 - self.beta + 1e-7)
            # Class weight: 1 / effective_num
            weights[i] = 1.0 / (effective_num + 1e-7)
        
        # Normalize weights
        weights = weights / weights.sum() * self.num_classes
        
        # Move to same device
        if hasattr(self, 'class_weights') and self.class_weights is not None:
            weights = weights.to(self.class_weights.device)
        
        self.register_buffer('class_weights', weights)
        
        weights_str = ", ".join([f"{w:.3f}" for w in weights.tolist()])
        self.logger.info(f"⚖️  CB-Focal - Updated class weights (β={self.beta}): [{weights_str}]")
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                update_weights: bool = False) -> torch.Tensor:
        """
        Forward pass of Class-Balanced Focal Loss.
        
        Args:
            predictions: Logits of shape (batch_size, num_classes)
            targets: Ground truth of shape (batch_size,)
            update_weights: Whether to update class weights
            
        Returns:
            CB-Focal loss value
        """
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Compute focal loss
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # Probability of true class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        # Apply class-balanced weights
        class_weights = self.class_weights.to(predictions.device)
        weights_per_sample = class_weights[targets]
        cb_focal_loss = weights_per_sample * focal_loss
        
        if self.reduction == 'mean':
            return cb_focal_loss.mean()
        elif self.reduction == 'sum':
            return cb_focal_loss.sum()
        else:
            return cb_focal_loss


class BCEWithLogitsOneVsRest(nn.Module):
    """One-vs-Rest BCEWithLogits for multi-class direction with optional class weights.

    This treats the C-way classification as C independent binary problems and
    averages the per-class BCE, which can be more stable for imbalanced classes.
    """

    def __init__(self, config: Dict[str, Any], pos_weight: Optional[torch.Tensor] = None, reduction: str = 'mean'):
        super().__init__()
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        self.reduction = reduction
        # pos_weight will be updated from data if not provided
        if pos_weight is None:
            pos_weight = torch.ones(self.num_classes)
        self.register_buffer('pos_weight', pos_weight)
        self.logger = logging.getLogger(__name__)

    def update_pos_weight(self, y_true: Union[torch.Tensor, np.ndarray]):
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        # Compute inverse frequency per class as pos_weight
        weight_dict = calculate_class_weights(y_true, self.direction_scheme, 'balanced')
        pw = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            pw[i] = weight_dict.get(i, 1.0)
        if hasattr(self, 'pos_weight') and self.pos_weight is not None:
            pw = pw.to(self.pos_weight.device)
        self.register_buffer('pos_weight', pw)
        self.logger.info(f"⚖️  Updated BCE pos_weight: {[round(float(x),3) for x in pw.tolist()]}")

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, update_weights: bool = False) -> torch.Tensor:
        # predictions: (N, C) logits; targets: (N,) class indices
        if targets.dtype != torch.long:
            targets = targets.long()
        # One-hot targets
        targets_ovr = F.one_hot(targets, num_classes=self.num_classes).float()
        if update_weights:
            self.update_pos_weight(targets)
        # BCE with logits per class
        loss = F.binary_cross_entropy_with_logits(predictions, targets_ovr, pos_weight=self.pos_weight.to(predictions.device), reduction='none')
        # Average over classes, then batch
        loss = loss.mean(dim=-1)
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class LDAMLoss(nn.Module):
    """
    Label-Distribution-Aware Margin Loss.
    
    Paper: "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss" (NeurIPS 2019)
    
    Key Innovation:
    - Adds class-specific margin to logits: margin ∝ n_i^{-1/4}
    - Larger margins for minority classes
    - Combines with re-weighting for best results
    
    Better than Focal Loss when:
    - Need explicit decision boundary adjustment
    - Want to push minority class samples away from decision boundary
    - Extreme imbalance with well-separated classes
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 max_m: float = 0.5,
                 scale: float = 30.0,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        self.max_m = max_m  # Maximum margin
        self.scale = scale  # Scaling factor for logits
        self.reduction = reduction
        
        # Margins per class (will be computed from data)
        self.register_buffer('margins', torch.zeros(self.num_classes))
        self.register_buffer('class_weights', torch.ones(self.num_classes))
        self.logger = logging.getLogger(__name__)
        
    def update_margins_and_weights(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Compute class-specific margins and weights."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Count samples per class
        unique, counts = np.unique(y_true, return_counts=True)
        n_samples = {int(cls): int(cnt) for cls, cnt in zip(unique, counts)}
        
        total = len(y_true)
        margins = torch.zeros(self.num_classes)
        weights = torch.zeros(self.num_classes)
        
        for i in range(self.num_classes):
            n_i = n_samples.get(i, 1)
            # Margin proportional to n_i^{-1/4}
            margins[i] = self.max_m * (1.0 / (n_i ** 0.25))
            # Also compute balanced weights
            weights[i] = total / (self.num_classes * n_i + 1e-7)
        
        # Normalize weights
        weights = weights / weights.sum() * self.num_classes
        
        # Move to device
        if hasattr(self, 'margins'):
            margins = margins.to(self.margins.device)
            weights = weights.to(self.class_weights.device)
        
        self.register_buffer('margins', margins)
        self.register_buffer('class_weights', weights)
        
        margins_str = ", ".join([f"{m:.3f}" for m in margins.tolist()])
        self.logger.info(f"📏 LDAM - Updated margins: [{margins_str}]")
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                update_weights: bool = False) -> torch.Tensor:
        """
        Forward pass of LDAM Loss.
        
        Args:
            predictions: Logits of shape (batch_size, num_classes)
            targets: Ground truth of shape (batch_size,)
            update_weights: Whether to update margins/weights
            
        Returns:
            LDAM loss value
        """
        if targets.dtype != torch.long:
            targets = targets.long()
        
        batch_size = predictions.size(0)
        
        # Get margins for each sample based on their true class
        margins_batch = self.margins.to(predictions.device)[targets]  # (batch_size,)
        
        # Create margin adjustment matrix
        margin_adjustments = torch.zeros_like(predictions)
        
        # For each sample, subtract margin from the logit of its true class
        for i in range(batch_size):
            margin_adjustments[i, targets[i]] = -margins_batch[i]
        
        # Apply margins to logits
        adjusted_logits = predictions + margin_adjustments
        
        # Scale logits
        scaled_logits = self.scale * adjusted_logits
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(scaled_logits, targets, reduction='none')
        
        # Apply class weights
        class_weights = self.class_weights.to(predictions.device)
        weights_per_sample = class_weights[targets]
        weighted_loss = weights_per_sample * loss
        
        if self.reduction == 'mean':
            return weighted_loss.mean()
        elif self.reduction == 'sum':
            return weighted_loss.sum()
        else:
            return weighted_loss


class BalancedSoftmaxCE(nn.Module):
    """
    Balanced Softmax Cross-Entropy Loss.
    
    Paper: "Balanced Meta-Softmax for Long-Tailed Visual Recognition" (NeurIPS 2020)
    
    Key Innovation:
    - Adjusts logits by class prior: z' = z + log(p(y))
    - Naturally incorporates class frequency into softmax
    - No additional hyperparameters needed
    
    Better than standard CE when:
    - Want principled way to incorporate priors
    - Need mathematically grounded solution
    - Prefer simplicity over complexity
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 reduction: str = 'mean'):
        super().__init__()
        
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        self.reduction = reduction
        
        # Class priors (will be computed from data)
        self.register_buffer('class_priors', torch.ones(self.num_classes) / self.num_classes)
        self.logger = logging.getLogger(__name__)
        # Label smoothing settings
        training_cfg = config.get('training', {})
        self.use_label_smoothing = training_cfg.get('use_label_smoothing', False)
        self.label_smoothing = float(training_cfg.get('label_smoothing_factor', 0.0)) if self.use_label_smoothing else 0.0
        
    def update_class_priors(self, y_true: Union[torch.Tensor, np.ndarray]):
        """Compute class priors from data."""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()
        
        # Count samples per class
        unique, counts = np.unique(y_true, return_counts=True)
        n_samples = {int(cls): int(cnt) for cls, cnt in zip(unique, counts)}
        
        total = len(y_true)
        priors = torch.zeros(self.num_classes)
        
        for i in range(self.num_classes):
            n_i = n_samples.get(i, 1)
            priors[i] = n_i / total
        
        # Move to device
        if hasattr(self, 'class_priors'):
            priors = priors.to(self.class_priors.device)
        
        self.register_buffer('class_priors', priors)
        
        priors_str = ", ".join([f"{p:.3f}" for p in priors.tolist()])
        self.logger.info(f"📊 Balanced Softmax - Updated priors: [{priors_str}]")
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                update_weights: bool = False) -> torch.Tensor:
        """
        Forward pass of Balanced Softmax CE.
        
        Args:
            predictions: Logits of shape (batch_size, num_classes)
            targets: Ground truth of shape (batch_size,)
            update_weights: Whether to update priors
            
        Returns:
            Balanced softmax CE loss
        """
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Adjust logits by log-priors
        priors = self.class_priors.to(predictions.device)
        log_priors = torch.log(priors + 1e-7)
        
        # Broadcasting: add log-priors to each logit
        adjusted_logits = predictions + log_priors.unsqueeze(0)
        
        # Standard cross-entropy on adjusted logits with optional label smoothing
        if self.use_label_smoothing and self.label_smoothing > 0.0:
            loss = F.cross_entropy(adjusted_logits, targets, reduction=self.reduction, label_smoothing=self.label_smoothing)
        else:
            loss = F.cross_entropy(adjusted_logits, targets, reduction=self.reduction)
        
        return loss


class EnhancedMultiTaskLoss(nn.Module):
    """
    Enhanced multi-task loss with class balancing and collapse detection.
    
    Features:
    - Automatic class balancing for direction prediction
    - Proper handling of quantile predictions
    - Collapse detection and early warning
    - Dynamic loss weighting
    """
    
    def __init__(self, config: Dict[str, Any], model_config):
        super().__init__()
        
        self.config = config
        self.model_config = model_config
        training_config = config.get('training', {})
        
        # Initialize logger first (needed for info messages below)
        self.logger = logging.getLogger(__name__)
        
        # Loss weights
        self.weights = training_config.get('loss_weights', {
            'direction': 2.0, 
            'ohlc': 1.0, 
            'volatility': 0.8
        })
        # Store base direction weight for warmup scheduling
        self._base_direction_weight = float(self.weights.get('direction', 1.0))
        
        # Direction classification scheme
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        # Direction loss selection with priority order (Phase 2 advanced losses first)
        # Priority: LDAM > Balanced Softmax > CB-Focal > Asymmetric > Focal > BCE-OVR > Balanced CE
        use_ldam_loss = training_config.get('use_ldam_loss', False)
        use_balanced_softmax = training_config.get('use_balanced_softmax', False)
        use_cb_focal = training_config.get('use_class_balanced_focal', False)
        use_asymmetric_loss = training_config.get('use_asymmetric_loss', False)
        use_focal_loss = training_config.get('use_focal_loss', True)
        use_bce_ovr = training_config.get('use_bce_ovr', True)
        
        if use_ldam_loss:
            # LDAM Loss: Best for explicit margin-based separation
            self.direction_loss_fn = LDAMLoss(
                config=config,
                max_m=training_config.get('ldam_max_m', 0.5),
                scale=training_config.get('ldam_scale', 30.0)
            )
            self.logger.info("📊 Using LDAMLoss for direction classification")
            
        elif use_balanced_softmax:
            # Balanced Softmax: Principled logit adjustment with priors
            self.direction_loss_fn = BalancedSoftmaxCE(config=config)
            self.logger.info("📊 Using BalancedSoftmaxCE for direction classification")
            
        elif use_cb_focal:
            # Class-Balanced Focal Loss: Effective number of samples reweighting
            self.direction_loss_fn = ClassBalancedFocalLoss(
                config=config,
                beta=training_config.get('cb_beta', 0.9999),
                gamma=training_config.get('cb_gamma', 2.0)
            )
            self.logger.info("📊 Using ClassBalancedFocalLoss for direction classification")
            # Warm start weights from full training distribution if available via model_config
            try:
                if hasattr(model_config, 'class_distribution'):
                    self.direction_loss_fn.update_class_weights(model_config.class_distribution)
            except Exception:
                pass
            
        elif use_asymmetric_loss:
            # AsymmetricLoss: Best for SEVERE class imbalance (recommended for 4-class problems)
            self.direction_loss_fn = AsymmetricLoss(
                config=config,
                gamma_neg=training_config.get('asymmetric_gamma_neg', 4.0),
                gamma_pos=training_config.get('asymmetric_gamma_pos', 1.0),
                clip=training_config.get('asymmetric_clip', 0.05)
            )
            self.logger.info("📊 Using AsymmetricLoss for direction classification")
            
        elif use_focal_loss:
            # FocalLoss: Good for moderate class imbalance
            self.direction_loss_fn = FocalLoss(
                config=config,
                alpha=training_config.get('focal_alpha', 1.0),
                gamma=training_config.get('focal_gamma', 2.0)
            )
            self.logger.info("📊 Using FocalLoss for direction classification")
            
        elif use_bce_ovr:
            # One-vs-Rest BCEWithLogits: stable gradients, supports class pos_weight
            self.direction_loss_fn = BCEWithLogitsOneVsRest(config=config)
            self.logger.info("📊 Using BCEWithLogits (One-vs-Rest) for direction classification")

        else:
            # BalancedCrossEntropyLoss: Standard baseline with class weights
            self.direction_loss_fn = BalancedCrossEntropyLoss(
                config=config,
                weight_method='balanced'
            )
            self.logger.info("📊 Using BalancedCrossEntropyLoss for direction classification")
        
        # OHLC loss (quantile or regression)
        self.use_quantile_loss = training_config.get('use_quantile_loss', True)
        if self.use_quantile_loss:
            # Get quantile levels from model config (TFT or MT)
            quantile_levels = self.model_config.get('quantile_levels') or torch.linspace(0.05, 0.95, num_quantiles).tolist()
            
            self.ohlc_loss_fn = QuantileLoss(quantile_levels)
        else:
            self.ohlc_loss_fn = nn.HuberLoss(delta=training_config.get('huber_delta', 0.8))
        
        # Volatility loss
        self.volatility_loss_fn = nn.SmoothL1Loss()
        
        # Collapse detection
        self.collapse_threshold = 0.85
        
        # Training state
        self.epoch = 0
        self.update_weights_every = 1  # Update class weights EVERY batch for anti-collapse
        self.batch_count = 0

        # Entropy regularization for anti-collapse
        training_config = config.get('training', {})
        self.use_entropy_reg = training_config.get('use_entropy_regularization', True)
        self.entropy_weight = training_config.get('entropy_regularization_weight', 0.01)

        # Distribution matching regularization (anti-collapse)
        # Encourage batch-average predicted class distribution to match a target (uniform or dataset priors)
        self.use_distribution_matching = training_config.get('use_distribution_matching', True)
        self.distribution_target = training_config.get('distribution_target', 'uniform')  # 'uniform' | 'dataset_priors'
        self.distribution_matching_weight = training_config.get('distribution_matching_weight', 0.5)
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

        # Temperature scaling and logit norm penalty
        # Static temperature (fallback)
        self.logit_temperature = float(training_config.get('logit_temperature', 1.5))
        # Scheduled temperature (preferred)
        self.logit_temperature_start = float(training_config.get('logit_temperature_start', self.logit_temperature))
        self.logit_temperature_end = float(training_config.get('logit_temperature_end', self.logit_temperature))
        self.logit_temperature_decay_epochs = int(training_config.get('logit_temperature_decay_epochs', 0))
        self.current_logit_temperature = self.logit_temperature_start
        self.logit_norm_weight = float(training_config.get('logit_norm_weight', 0.001))
        # Balanced Softmax prior update mode: 'batch' or 'dataset'
        self.bsx_update_mode = training_config.get('balanced_softmax_update_mode', 'dataset')
        # Direction weight warmup epochs
        self.direction_warmup_epochs = int(training_config.get('direction_warmup_epochs', 5))
        
    def forward(self, 
                predictions: Dict[str, torch.Tensor], 
                y_direction: torch.Tensor, 
                y_ohlc: torch.Tensor, 
                y_volatility: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass with enhanced loss computation.
        
        Returns:
            Dictionary with total loss and component losses
        """
        losses = {}
        total_loss = 0.0
        
        # Direction loss with class balancing
        if 'direction' in predictions:
            raw_direction_logits = predictions['direction']
            # For LDAM, use raw logits (LDAM applies its own scaling). Otherwise, use temperature-scaled logits.
            is_ldam = hasattr(self.direction_loss_fn, 'update_margins_and_weights')
            if is_ldam:
                loss_input_logits = raw_direction_logits
            else:
                temperature = max(self.current_logit_temperature, 1e-6)
                loss_input_logits = raw_direction_logits / temperature
            # For regularizers (entropy, distribution), use softened logits to measure diversity
            direction_pred = raw_direction_logits / max(self.current_logit_temperature, 1e-6)
            
            # Validate prediction shape
            if loss_input_logits.size(-1) != self.num_classes:
                raise ValueError(
                    f"Direction prediction has {loss_input_logits.size(-1)} classes, "
                    f"expected {self.num_classes} for scheme '{self.direction_scheme}'"
                )
            
            # Update weights periodically (every batch for aggressive anti-collapse)
            update_weights = (self.batch_count % self.update_weights_every == 0)
            
            # Update class weights/priors/margins based on loss type
            if update_weights:
                if hasattr(self.direction_loss_fn, 'update_margins_and_weights'):
                    # LDAMLoss
                    self.direction_loss_fn.update_margins_and_weights(y_direction)
                elif hasattr(self.direction_loss_fn, 'update_class_priors') and self.bsx_update_mode == 'batch':
                    # BalancedSoftmaxCE - update priors from batch only if configured
                    self.direction_loss_fn.update_class_priors(y_direction)
                elif hasattr(self.direction_loss_fn, 'update_class_weights'):
                    # AsymmetricLoss, ClassBalancedFocalLoss, BalancedCrossEntropyLoss
                    self.direction_loss_fn.update_class_weights(y_direction)
            
            # Compute direction loss
            if hasattr(self.direction_loss_fn, 'update_alpha'):
                # FocalLoss (has special update_alpha method)
                direction_loss = self.direction_loss_fn(
                    loss_input_logits, y_direction, update_weights
                )
            else:
                # All other losses (AsymmetricLoss, CB-Focal, LDAM, BalancedSoftmax, etc.)
                direction_loss = self.direction_loss_fn(loss_input_logits, y_direction, update_weights)
            
            # Add entropy regularization to encourage diverse predictions (anti-collapse)
            if self.use_entropy_reg and self.entropy_weight > 0:
                # Compute prediction entropy (higher = more diverse)
                probs = torch.softmax(direction_pred, dim=-1)
                # Clamp to avoid log(0)
                probs = torch.clamp(probs, min=1e-7, max=1.0)
                entropy = -torch.sum(probs * torch.log(probs), dim=-1).mean()
                
                # Negative entropy loss (we want to MAXIMIZE entropy = MINIMIZE negative entropy)
                # Higher entropy = more diverse predictions
                # entropy_loss = -entropy  # Negative because we want to maximize
                
                # Add to total direction loss
                # direction_loss = direction_loss + self.entropy_weight * entropy_loss

                # Maximum possible entropy for uniform distribution
                max_entropy = torch.log(torch.tensor(float(self.num_classes)))
                
                # Entropy penalty: penalize LOW entropy (we want HIGH entropy for diversity)
                # Scale by max_entropy to normalize across different numbers of classes
                entropy_penalty = (max_entropy - entropy) / max_entropy
                
                # Add to total direction loss (always positive contribution)
                direction_loss = direction_loss + self.entropy_weight * entropy_penalty
                
                # Log entropy periodically
                if update_weights:
                    # self.logger.info(f"🔄 Prediction Entropy: {entropy.item():.4f} (higher is better, target > 1.0)")
                    normalized_entropy = entropy.item() / max_entropy.item()
                    self.logger.info(f"🔄 Prediction Entropy: {entropy.item():.4f} (normalized: {normalized_entropy:.3f}, target=1.0)")

            # Add distribution matching regularization (combat single-class collapse)
            if self.use_distribution_matching:
                probs = torch.softmax(direction_pred, dim=-1)
                avg_probs = torch.clamp(probs.mean(dim=0), min=1e-7, max=1.0)
                if self.distribution_target == 'dataset_priors':
                    # Use current batch as proxy for priors to reduce overhead
                    counts = torch.bincount(y_direction, minlength=self.num_classes).float()
                    target_dist = counts / counts.sum().clamp(min=1.0)
                else:
                    # Uniform distribution
                    target_dist = torch.full_like(avg_probs, 1.0 / self.num_classes)
                # KL(avg_probs || target_dist) with gradient through avg_probs
                dist_loss = self.kl_div(torch.log(avg_probs), target_dist.detach())
                direction_loss = direction_loss + self.distribution_matching_weight * dist_loss
                if update_weights:
                    self.logger.info(f"🔧 Distribution KL: {dist_loss.item():.4f} (target={self.distribution_target})")

            # Logit norm penalty to prevent extreme logits (encourage higher entropy)
            if self.logit_norm_weight > 0:
                logit_norm = torch.mean(raw_direction_logits.pow(2))
                direction_loss = direction_loss + self.logit_norm_weight * logit_norm
            
            losses['direction'] = direction_loss
            total_loss += self.weights['direction'] * direction_loss
            
            # Log class distribution periodically
            if update_weights:
                collapse_info = detect_class_collapse(direction_pred, self.collapse_threshold)
                self.logger.info(f"Direction predictions - Entropy: {collapse_info['entropy']:.3f}, "
                               f"Unique classes: {collapse_info['unique_classes']}")
        
        # OHLC loss
        if 'ohlc' in predictions:
            ohlc_pred = predictions['ohlc']
            
            if self.use_quantile_loss:
                # Handle quantile predictions
                if ohlc_pred.dim() == 4:
                    # Shape: (batch, horizon, 4, num_quantiles)
                    batch_size, horizon, ohlc_dim, num_quantiles = ohlc_pred.shape
                    
                    # Reshape for quantile loss: (batch, num_quantiles, horizon*4)
                    ohlc_pred_reshaped = ohlc_pred.permute(0, 3, 1, 2).reshape(batch_size, num_quantiles, -1)
                    ohlc_loss = self.ohlc_loss_fn(ohlc_pred_reshaped, y_ohlc)
                else:
                    # Fallback to standard loss
                    ohlc_loss = self.ohlc_loss_fn(ohlc_pred, y_ohlc)
            else:
                # Standard regression loss
                if ohlc_pred.dim() == 4:
                    # Take median quantile
                    median_idx = ohlc_pred.size(-1) // 2
                    ohlc_pred = ohlc_pred[:, :, :, median_idx].reshape(ohlc_pred.size(0), -1)
                
                ohlc_loss = self.ohlc_loss_fn(ohlc_pred, y_ohlc)
            
            losses['ohlc'] = ohlc_loss
            total_loss += self.weights['ohlc'] * ohlc_loss
        
        # Volatility loss
        if 'volatility' in predictions:
            vol_pred = predictions['volatility']
            vol_loss = self.volatility_loss_fn(vol_pred, y_volatility)
            
            losses['volatility'] = vol_loss
            total_loss += self.weights['volatility'] * vol_loss
        
        # Update batch count
        self.batch_count += 1
        
        # Add total loss
        losses['total'] = total_loss
        
        return losses
    
    def update_epoch(self, epoch: int):
        """Update epoch for adaptive behavior."""
        self.epoch = epoch
        # Direction loss warmup schedule to avoid early collapse
        if self.direction_warmup_epochs > 0 and self._base_direction_weight > 0:
            scale = min(1.0, max(0.2, (epoch + 1) / float(self.direction_warmup_epochs)))
            self.weights['direction'] = self._base_direction_weight * scale
        # Update temperature schedule (linear decay from start to end over decay_epochs)
        if self.logit_temperature_decay_epochs and self.logit_temperature_decay_epochs > 0:
            progress = min(1.0, max(0.0, (epoch + 1) / float(self.logit_temperature_decay_epochs)))
            self.current_logit_temperature = (
                self.logit_temperature_start + (self.logit_temperature_end - self.logit_temperature_start) * progress
            )
    
    def get_loss_weights(self) -> Dict[str, float]:
        """Get current loss weights."""
        return self.weights.copy()
    
    def set_loss_weights(self, weights: Dict[str, float]):
        """Set new loss weights."""
        self.weights.update(weights)


class QuantileLoss(nn.Module):
    """
    Quantile regression loss with non-crossing constraints.
    """
    
    def __init__(self, quantile_levels: List[float] = None):
        super().__init__()
        
        if quantile_levels is None:
            self.quantile_levels = [0.05, 0.25, 0.5, 0.75, 0.95]
        else:
            self.quantile_levels = quantile_levels
        
        self.register_buffer('quantiles', torch.tensor(self.quantile_levels))
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute quantile loss.
        
        Args:
            predictions: Quantile predictions of shape (batch, num_quantiles, features)
            targets: Ground truth targets of shape (batch, features)
            
        Returns:
            Quantile loss
        """
        # Expand targets to match quantile dimensions
        if targets.dim() == 2:
            targets = targets.unsqueeze(1).expand(-1, len(self.quantile_levels), -1)
        
        # Move quantiles to same device as predictions
        quantiles = self.quantiles.to(predictions.device)
        
        # Compute quantile loss
        errors = targets - predictions
        quantile_loss = torch.max(
            quantiles.view(1, -1, 1) * errors,
            (quantiles.view(1, -1, 1) - 1) * errors
        )
        
        return quantile_loss.mean()


def create_loss_function(config: Dict[str, Any], model_config) -> nn.Module:
    """
    Factory function to create appropriate loss function.
    
    Args:
        config: System configuration
        
    Returns:
        Loss function module
    """
    return EnhancedMultiTaskLoss(config, model_config)

