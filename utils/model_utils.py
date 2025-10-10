"""
Utility functions for model architectures and heads.
Centralized logic to ensure consistency across models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from typing import Dict, Any, List, Optional, Union, Literal
import logging
import math
from utils.target_utils import get_num_classes_for_scheme


class MultiHeadAttention(nn.Module):
    """Simplified multi-head attention for feature enhancement."""
    
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.size()
        
        # Generate Q, K, V
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        # Output projection and residual connection
        output = self.w_o(context)
        return self.layer_norm(x + output)


class ResidualBlock(nn.Module):
    """Residual block for better gradient flow."""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.layers(x))


class FocalLoss(nn.Module):
    """Focal loss for addressing class imbalance."""
    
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


class DirectionHead(nn.Module):
    """
    Enhanced direction classification head with aggressive anti-collapse measures.
    
    Key Features:
    - Dynamic adaptation to different classification schemes (binary, ternary, multi-class)
    - Multiple architecture options: MLP, attention-based, residual
    - Advanced normalization and regularization techniques
    - Multiple loss functions support (CrossEntropy, Focal, Label Smoothing)
    - Proper initialization and gradient stability
    - Feature importance weighting
    - Anti-collapse measures: label smoothing, temperature scaling, margin-based logits, dropout tuning
    """
    
    def __init__(self, 
                 input_dim: int, 
                 config: Dict[str, Any],
                 dropout: float = 0.1,
                 architecture: Literal['mlp', 'attention', 'residual', 'hybrid'] = 'hybrid'):
        super().__init__()
        
        # Get classification scheme from config
        direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(direction_scheme)
        self.scheme = direction_scheme
        self.architecture = architecture
        
        # Training configuration
        training_cfg = config.get('training', {}) if isinstance(config, dict) else {}
        
        # Architecture parameters
        self.hidden_dims = [input_dim, max(input_dim // 2, 32), max(input_dim // 4, 16), max(input_dim // 8, 8)]
        # Ensure dimensions make sense for the input size
        if input_dim < 32:
            self.hidden_dims = [input_dim, max(input_dim // 2, 8), max(input_dim // 4, 4), 2]
        
        # Feature importance weighting
        self.use_feature_weighting = training_cfg.get('use_feature_weighting', True)
        if self.use_feature_weighting:
            self.feature_weights = nn.Parameter(torch.ones(input_dim))
        
        # Anti-collapse measures
        self.label_smoothing = training_cfg.get('label_smoothing_factor', 0.1)  # Default 0.1 for anti-collapse
        self.use_label_smoothing = self.label_smoothing > 0.0
        
        # Temperature scaling (aggressive initial cooling)
        self.temperature_scaling = training_cfg.get('temperature_scaling', 2.0)  # Higher initial temperature
        self.adaptive_temperature = training_cfg.get('adaptive_temperature', True)
        self.min_temperature = training_cfg.get('min_temperature', 1.0)
        
        # Margin-based logits (ArcFace-like)
        self.use_margin_logits = training_cfg.get('use_margin_logits', True)
        self.margin_scale = training_cfg.get('margin_scale', 30.0)  # Scaling factor
        self.margin_penalty = training_cfg.get('margin_penalty', 0.5)  # Margin penalty
        
        # Dropout tuning (higher dropout for anti-collapse)
        self.adaptive_dropout = training_cfg.get('adaptive_dropout', True)
        self.base_dropout = dropout
        self.max_dropout = min(dropout * 3.0, 0.5)  # Cap at 50%
        
        # Weight normalization for stable gradients
        self.use_weight_norm = training_cfg.get('use_weight_norm', True)
        
        # Build architecture
        self._build_architecture(dropout, training_cfg)
        
        # Loss function configuration
        self.loss_type = training_cfg.get('loss_type', 'cross_entropy')
        self.focal_alpha = training_cfg.get('focal_alpha', 1.0)
        self.focal_gamma = training_cfg.get('focal_gamma', 2.0)
        
        # Logit processing
        self.center_logits = bool(training_cfg.get('center_direction_logits', True))
        self.logit_centering_eps = float(training_cfg.get('logit_centering_eps', 1e-4))
        
        # Gradient stability
        self.gradient_clip_value = training_cfg.get('gradient_clip_value', 1.0)
        
        # Training state for adaptive measures
        self.training_step = 0
        self.collapse_history = []
        
        # Initialize weights
        self._init_weights()
        
        # Log configuration
        logger = logging.getLogger(__name__)
        logger.info(f"Enhanced DirectionHead with Anti-Collapse: scheme={direction_scheme}, num_classes={self.num_classes}, architecture={architecture}")
        logger.info(f"Anti-collapse measures: label_smoothing={self.label_smoothing}, temperature={self.temperature_scaling}, margin_logits={self.use_margin_logits}")
    
    def _build_architecture(self, dropout: float, training_cfg: Dict[str, Any]):
        """Build the specified architecture."""
        if self.architecture == 'mlp':
            self._build_mlp_architecture(dropout)
        elif self.architecture == 'attention':
            self._build_attention_architecture(dropout)
        elif self.architecture == 'residual':
            self._build_residual_architecture(dropout)
        elif self.architecture == 'hybrid':
            self._build_hybrid_architecture(dropout)
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
    
    def _build_mlp_architecture(self, dropout: float):
        """Build deep MLP with advanced normalization and anti-collapse measures."""
        layers = []
        
        for i in range(len(self.hidden_dims) - 1):
            # Linear layer with optional weight normalization
            linear = nn.Linear(self.hidden_dims[i], self.hidden_dims[i+1])
            if self.use_weight_norm:
                linear = weight_norm(linear)
            layers.append(linear)
            
            # Normalization
            layers.append(nn.LayerNorm(self.hidden_dims[i+1]))
            
            # Activation
            layers.append(nn.GELU())
            
            # Adaptive dropout (higher in earlier layers for regularization)
            if self.adaptive_dropout:
                current_dropout = dropout * (2.0 ** i) * 0.5  # Increasing dropout
                current_dropout = min(current_dropout, self.max_dropout)
            else:
                current_dropout = dropout * (0.5 ** i)  # Decreasing dropout
            
            layers.append(nn.Dropout(current_dropout))
        
        # Final classification layer with weight normalization
        final_linear = nn.Linear(self.hidden_dims[-1], self.num_classes)
        if self.use_weight_norm:
            final_linear = weight_norm(final_linear)
        layers.append(final_linear)
        
        self.head = nn.Sequential(*layers)
    
    def _build_attention_architecture(self, dropout: float):
        """Build attention-based architecture."""
        # Input projection
        self.input_proj = nn.Linear(self.hidden_dims[0], self.hidden_dims[1])
        
        # Multi-head attention (treating features as sequence)
        self.attention = MultiHeadAttention(self.hidden_dims[1], n_heads=4, dropout=dropout)
        
        # Feature aggregation
        self.feature_aggregator = nn.Sequential(
            nn.Linear(self.hidden_dims[1], self.hidden_dims[2]),
            nn.LayerNorm(self.hidden_dims[2]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dims[2], self.num_classes)
        )
    
    def _build_residual_architecture(self, dropout: float):
        """Build residual architecture with skip connections."""
        # Input projection to standard dimension
        self.input_proj = nn.Linear(self.hidden_dims[0], self.hidden_dims[1])
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(self.hidden_dims[1], dropout) for _ in range(3)
        ])
        
        # Final classification
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dims[1], self.hidden_dims[2]),
            nn.LayerNorm(self.hidden_dims[2]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dims[2], self.num_classes)
        )
    
    def _build_hybrid_architecture(self, dropout: float):
        """Build hybrid architecture combining multiple approaches."""
        # Feature enhancement branch
        self.feature_enhancer = nn.Sequential(
            nn.Linear(self.hidden_dims[0], self.hidden_dims[1]),
            nn.LayerNorm(self.hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Residual processing
        self.residual_block = ResidualBlock(self.hidden_dims[1], dropout * 0.5)
        
        # Attention mechanism (simplified)
        self.self_attention = nn.MultiheadAttention(
            self.hidden_dims[1], num_heads=4, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(self.hidden_dims[1])
        
        # Final classification with multiple pathways
        self.pathway1 = nn.Sequential(
            nn.Linear(self.hidden_dims[1], self.hidden_dims[2]),
            nn.LayerNorm(self.hidden_dims[2]),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.pathway2 = nn.Sequential(
            nn.Linear(self.hidden_dims[1], self.hidden_dims[2]),
            nn.BatchNorm1d(self.hidden_dims[2]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion and final classification
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dims[2] * 2, self.hidden_dims[3]),
            nn.LayerNorm(self.hidden_dims[3]),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(self.hidden_dims[3], self.num_classes)
        )
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Use different initialization strategies
                if hasattr(module, 'weight') and module.weight.size(-1) == self.num_classes:
                    # Final classification layer - careful initialization
                    nn.init.xavier_uniform_(module.weight, gain=0.1)
                    if module.bias is not None:
                        # Initialize with slight bias towards balanced predictions
                        nn.init.constant_(module.bias, -math.log(self.num_classes - 1))
                else:
                    # Hidden layers
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with anti-collapse measures.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Raw logits of shape (batch_size, num_classes)
        """
        # Feature weighting
        if self.use_feature_weighting:
            x = x * torch.sigmoid(self.feature_weights)
        
        # Architecture-specific forward pass
        if self.architecture == 'mlp':
            logits = self._forward_mlp(x)
        elif self.architecture == 'attention':
            logits = self._forward_attention(x)
        elif self.architecture == 'residual':
            logits = self._forward_residual(x)
        elif self.architecture == 'hybrid':
            logits = self._forward_hybrid(x)
        
        # Apply margin-based logits (ArcFace-like) for better class separation
        if self.use_margin_logits and self.training:
            logits = self._apply_margin_logits(logits)
        
        # Adaptive temperature scaling based on training progress
        current_temp = self._get_current_temperature()
        if current_temp != 1.0:
            logits = logits / current_temp
        
        # Logit centering and normalization for stability
        if self.center_logits:
            mean = logits.mean(dim=-1, keepdim=True)
            std = logits.std(dim=-1, keepdim=True)
            logits = (logits - mean) / (std + self.logit_centering_eps)
        
        # Update training state
        if self.training:
            self.training_step += 1
            self._update_collapse_history(logits)
        
        return logits
    
    def _apply_margin_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply margin-based penalty to encourage class separation."""
        if not self.training:
            return logits
        
        # Normalize logits to unit sphere (like ArcFace)
        logits_norm = F.normalize(logits, p=2, dim=1)
        
        # Scale by margin scale factor
        scaled_logits = logits_norm * self.margin_scale
        
        # Add margin penalty to encourage separation
        # Subtract small penalty from all logits to prevent overconfidence
        margin_penalty = self.margin_penalty * torch.ones_like(scaled_logits)
        
        return scaled_logits - margin_penalty
    
    def _get_current_temperature(self) -> float:
        """Get current temperature based on training progress and collapse history."""
        if not self.adaptive_temperature:
            return self.temperature_scaling
        
        # Start with base temperature
        current_temp = self.temperature_scaling
        
        # Reduce temperature as training progresses (cooling schedule)
        if self.training_step > 0:
            # Linear cooling over first 1000 steps
            cooling_progress = min(1.0, self.training_step / 1000.0)
            current_temp = self.temperature_scaling - (self.temperature_scaling - self.min_temperature) * cooling_progress
        
        # Increase temperature if recent collapse detected
        if len(self.collapse_history) > 0:
            recent_collapses = sum(self.collapse_history[-10:])  # Last 10 checks
            if recent_collapses > 5:  # More than 50% collapse rate
                current_temp = max(current_temp, self.temperature_scaling * 1.5)  # Heat up
        
        return max(current_temp, self.min_temperature)
    
    def _update_collapse_history(self, logits: torch.Tensor):
        """Update collapse detection history."""
        # Check for collapse every 100 steps to avoid overhead
        if self.training_step % 100 == 0:
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                max_prob = probs.max(dim=-1)[0].mean().item()
                
                # Detect collapse if average max probability > 0.85
                is_collapsed = max_prob > 0.85
                self.collapse_history.append(is_collapsed)
                
                # Keep only last 50 checks
                if len(self.collapse_history) > 50:
                    self.collapse_history = self.collapse_history[-50:]
    
    def _forward_mlp(self, x: torch.Tensor) -> torch.Tensor:
        """MLP forward pass."""
        return self.head(x)
    
    def _forward_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Attention-based forward pass."""
        # Project input
        x = self.input_proj(x)
        
        # Add sequence dimension for attention (treat each feature as a token)
        x = x.unsqueeze(1)  # (batch, 1, features)
        
        # Self-attention
        x = self.attention(x)
        
        # Remove sequence dimension and classify
        x = x.squeeze(1)
        return self.feature_aggregator(x)
    
    def _forward_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Residual forward pass."""
        x = self.input_proj(x)
        
        # Apply residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        return self.classifier(x)
    
    def _forward_hybrid(self, x: torch.Tensor) -> torch.Tensor:
        """Hybrid forward pass."""
        # Feature enhancement
        x = self.feature_enhancer(x)
        
        # Residual processing
        x = self.residual_block(x)
        
        # Self-attention
        x_seq = x.unsqueeze(1)  # Add sequence dimension
        attn_out, _ = self.self_attention(x_seq, x_seq, x_seq)
        x_attn = self.attention_norm(x + attn_out.squeeze(1))
        
        # Dual pathways
        path1 = self.pathway1(x_attn)
        path2 = self.pathway2(x_attn)
        
        # Fusion
        combined = torch.cat([path1, path2], dim=-1)
        return self.fusion(combined)
    
    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities (for inference only)."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_predictions(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions (for inference only)."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)
    
    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss with configurable loss functions."""
        if self.loss_type == 'focal':
            return FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)(logits, targets)
        elif self.loss_type == 'label_smoothing':
            return F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)
        else:
            return F.cross_entropy(logits, targets)
    
    def get_feature_importance(self) -> torch.Tensor:
        """Get learned feature importance weights."""
        if self.use_feature_weighting:
            return torch.sigmoid(self.feature_weights).detach()
        else:
            return torch.ones(self.hidden_dims[0])
    
    def get_collapse_status(self) -> Dict[str, Any]:
        """Get current collapse detection status."""
        if len(self.collapse_history) == 0:
            return {
                'total_checks': 0,
                'collapse_rate': 0.0,
                'recent_collapse_rate': 0.0,
                'current_temperature': self._get_current_temperature(),
                'training_step': self.training_step
            }
        
        total_collapses = sum(self.collapse_history)
        recent_collapses = sum(self.collapse_history[-10:]) if len(self.collapse_history) >= 10 else sum(self.collapse_history)
        recent_checks = min(10, len(self.collapse_history))
        
        return {
            'total_checks': len(self.collapse_history),
            'collapse_rate': total_collapses / len(self.collapse_history),
            'recent_collapse_rate': recent_collapses / recent_checks if recent_checks > 0 else 0.0,
            'current_temperature': self._get_current_temperature(),
            'training_step': self.training_step
        }
    
    def reset_collapse_history(self):
        """Reset collapse detection history (useful between epochs)."""
        self.collapse_history = []
        self.training_step = 0

class VolatilityHead(nn.Module):
    """
    Standardized volatility prediction head.
    
    Key Features:
    - Ensures positive outputs using softplus
    - Proper scaling for volatility values
    - Consistent architecture across models
    """
    
    def __init__(self, 
                 input_dim: int, 
                 forecast_horizon: int,
                 dropout: float = 0.1):
        super().__init__()
        
        self.forecast_horizon = forecast_horizon
        hidden_dim = input_dim // 2
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, forecast_horizon),
            nn.Softplus()  # Ensure positive volatility
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning positive volatility predictions.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Volatility predictions of shape (batch_size, forecast_horizon)
        """
        return self.head(x)


class OHLCHead(nn.Module):
    """
    Standardized OHLC prediction head with uncertainty quantification.
    
    Key Features:
    - Quantile regression for uncertainty estimation
    - Non-crossing quantile constraints
    - Proper scaling for OHLC values
    """
    
    def __init__(self, 
                 input_dim: int, 
                 forecast_horizon: int,
                 num_quantiles: int = 5,
                 quantile_levels: Optional[List[float]] = None,
                 dropout: float = 0.1):
        super().__init__()
        
        self.forecast_horizon = forecast_horizon
        self.num_quantiles = num_quantiles
        
        if quantile_levels is None:
            self.quantile_levels = torch.linspace(0.05, 0.95, num_quantiles)
        else:
            self.quantile_levels = torch.tensor(quantile_levels)
        
        # Output dimension: forecast_horizon * 4 (OHLC) * num_quantiles
        output_dim = forecast_horizon * 4 * num_quantiles
        
        hidden_dim = input_dim // 2
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning OHLC quantile predictions.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            OHLC quantile predictions of shape (batch_size, forecast_horizon, 4, num_quantiles)
        """
        batch_size = x.size(0)
        raw_output = self.head(x)
        
        # Reshape to (batch_size, forecast_horizon, 4, num_quantiles)
        output = raw_output.view(batch_size, self.forecast_horizon, 4, self.num_quantiles)
        
        # Ensure non-crossing quantiles by sorting
        output, _ = torch.sort(output, dim=-1)
        
        return output
    
    def get_mean_prediction(self, x: torch.Tensor) -> torch.Tensor:
        """Get mean OHLC predictions (median quantile)."""
        quantiles = self.forward(x)
        median_idx = self.num_quantiles // 2
        return quantiles[:, :, :, median_idx]


def create_prediction_heads(input_dim: int,
                          config: Dict[str, Any],
                          forecast_horizon: int,
                          dropout: float = 0.1,
                          num_quantiles: int = 5,
                          quantile_levels: Optional[List[float]] = None) -> nn.ModuleDict:
    """
    Create standardized prediction heads for financial models.
    
    Args:
        input_dim: Input feature dimension
        config: Model configuration
        forecast_horizon: Number of time steps to predict
        dropout: Dropout rate
        
    Returns:
        ModuleDict containing all prediction heads
    """
    heads = nn.ModuleDict()
    
    # Direction head (always included)
    heads['direction'] = DirectionHead(input_dim, config, dropout)
    
    # OHLC head
    num_quantiles = num_quantiles or 5
    quantile_levels = quantile_levels or None
    heads['ohlc'] = OHLCHead(
        input_dim, forecast_horizon, num_quantiles, quantile_levels, dropout
    )
    
    # Volatility head
    heads['volatility'] = VolatilityHead(input_dim, forecast_horizon, dropout)
    
    return heads


def validate_model_outputs(outputs: Dict[str, torch.Tensor],
                          config: Dict[str, Any],
                          forecast_horizon: int,
                          batch_size: int) -> Dict[str, Any]:
    """
    Validate model outputs have correct shapes and properties.
    
    Args:
        outputs: Model outputs dictionary
        config: Model configuration
        forecast_horizon: Expected forecast horizon
        batch_size: Expected batch size
        
    Returns:
        Validation results
    """
    issues = []
    
    # Get expected values
    direction_scheme = config['data'].get('direction_classification', 'multi_class')
    expected_classes = get_num_classes_for_scheme(direction_scheme)
    num_quantiles = config.get('num_quantiles', 5)
    
    # Validate direction output
    if 'direction' in outputs:
        dir_shape = outputs['direction'].shape
        expected_dir_shape = (batch_size, expected_classes)
        if dir_shape != expected_dir_shape:
            issues.append(f"Direction shape mismatch: got {dir_shape}, expected {expected_dir_shape}")
    
    # Validate OHLC output
    if 'ohlc' in outputs:
        ohlc_shape = outputs['ohlc'].shape
        expected_ohlc_shape = (batch_size, forecast_horizon, 4, num_quantiles)
        if ohlc_shape != expected_ohlc_shape:
            issues.append(f"OHLC shape mismatch: got {ohlc_shape}, expected {expected_ohlc_shape}")
    
    # Validate volatility output
    if 'volatility' in outputs:
        vol_shape = outputs['volatility'].shape
        expected_vol_shape = (batch_size, forecast_horizon)
        if vol_shape != expected_vol_shape:
            issues.append(f"Volatility shape mismatch: got {vol_shape}, expected {expected_vol_shape}")
        
        # Check that volatility values are positive
        if torch.any(outputs['volatility'] < 0):
            issues.append("Volatility contains negative values")
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'expected_classes': expected_classes,
        'num_quantiles': num_quantiles
    }


def log_model_outputs(outputs: Dict[str, torch.Tensor],
                     logger: logging.Logger,
                     prefix: str = ""):
    """Log model output shapes and statistics."""
    logger.info(f"{prefix}Model Outputs:")
    
    for name, tensor in outputs.items():
        if isinstance(tensor, torch.Tensor):
            logger.info(f"  {name}: shape={tensor.shape}, dtype={tensor.dtype}")
            
            # Log basic statistics
            if tensor.numel() > 0:
                logger.info(f"    mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}")
                logger.info(f"    min={tensor.min().item():.4f}, max={tensor.max().item():.4f}")
        else:
            logger.info(f"  {name}: {type(tensor)}")


class ModelOutputProcessor:
    """Process and standardize model outputs for loss calculation and inference."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
    def process_direction_output(self, direction_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Process direction output for training and inference."""
        # Ensure correct shape
        if direction_logits.dim() == 1:
            direction_logits = direction_logits.unsqueeze(0)
        
        batch_size = direction_logits.size(0)
        
        # Validate number of classes
        if direction_logits.size(-1) != self.num_classes:
            raise ValueError(
                f"Direction output has {direction_logits.size(-1)} classes, "
                f"expected {self.num_classes} for scheme '{self.direction_scheme}'"
            )
        
        return {
            'logits': direction_logits,
            'probabilities': F.softmax(direction_logits, dim=-1),
            'predictions': torch.argmax(direction_logits, dim=-1)
        }
    
    def process_ohlc_output(self, ohlc_output: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Process OHLC output for training and inference."""
        batch_size = ohlc_output.size(0)
        
        # Handle different output formats
        if ohlc_output.dim() == 2:
            # Reshape flat output to (batch, horizon, 4, quantiles)
            forecast_horizon = self.config.get('forecast_horizon', 4)
            num_quantiles = self.config.get('num_quantiles', 5)
            
            expected_size = forecast_horizon * 4 * num_quantiles
            if ohlc_output.size(-1) == expected_size:
                ohlc_output = ohlc_output.view(batch_size, forecast_horizon, 4, num_quantiles)
            else:
                raise ValueError(f"Cannot reshape OHLC output: got {ohlc_output.shape}")
        
        # Ensure quantiles are properly ordered
        ohlc_output, _ = torch.sort(ohlc_output, dim=-1)
        
        # Extract mean prediction (median quantile)
        median_idx = ohlc_output.size(-1) // 2
        mean_prediction = ohlc_output[:, :, :, median_idx]
        
        return {
            'quantiles': ohlc_output,
            'mean': mean_prediction,
            'lower_bound': ohlc_output[:, :, :, 0],
            'upper_bound': ohlc_output[:, :, :, -1]
        }
    
    def process_volatility_output(self, volatility_output: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Process volatility output for training and inference."""
        # Ensure positive values
        volatility_output = torch.clamp(volatility_output, min=1e-6)
        
        return {
            'predictions': volatility_output,
            'mean': volatility_output.mean(dim=-1, keepdim=True),
            'std': volatility_output.std(dim=-1, keepdim=True)
        }

