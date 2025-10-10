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
    Enhanced direction classification head with anti-collapse mechanisms.
    
    Key Features:
    - Dynamic adaptation to different classification schemes (binary, ternary, multi-class)
    - Multiple architecture options: MLP, attention-based, residual, hybrid
    - Advanced anti-collapse mechanisms: margins, temperature scaling, dropout
    - Multiple loss functions support (CrossEntropy, Focal, Label Smoothing)
    - Proper initialization and gradient stability
    - Feature importance weighting
    - Cosine/Additive margins for better class separation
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
        
        # Enhanced dropout for anti-collapse (increase from default)
        self.dropout_rate = max(dropout, 0.2)  # Minimum 0.2 dropout
        
        # Feature importance weighting
        self.use_feature_weighting = training_cfg.get('use_feature_weighting', True)
        if self.use_feature_weighting:
            self.feature_weights = nn.Parameter(torch.ones(input_dim))
        
        # Build architecture
        self._build_architecture(self.dropout_rate, training_cfg)
        
        # Loss function configuration
        self.loss_type = training_cfg.get('loss_type', 'cross_entropy')
        self.label_smoothing = training_cfg.get('label_smoothing', 0.0)
        self.focal_alpha = training_cfg.get('focal_alpha', 1.0)
        self.focal_gamma = training_cfg.get('focal_gamma', 2.0)
        
        # Anti-collapse mechanisms
        self.use_margin = training_cfg.get('use_direction_margin', True)
        self.margin_type = training_cfg.get('direction_margin_type', 'cosine')  # 'cosine', 'additive', 'arcface'
        self.margin_scale = training_cfg.get('direction_margin_scale', 30.0)
        self.margin_value = training_cfg.get('direction_margin_value', 0.35)
        
        # Logit processing and temperature
        self.center_logits = bool(training_cfg.get('center_direction_logits', True))
        self.logit_centering_eps = float(training_cfg.get('logit_centering_eps', 1e-4))
        self.temperature_scaling = training_cfg.get('temperature_scaling', 1.5)  # Increased default
        self.adaptive_temperature = training_cfg.get('adaptive_temperature', True)
        
        # Gradient stability
        self.gradient_clip_value = training_cfg.get('gradient_clip_value', 1.0)
        
        # Weight normalization for final layer (helps with collapse)
        self.use_weight_norm = training_cfg.get('use_weight_norm_direction', True)
        
        # Initialize weights
        self._init_weights()
        
        # Apply weight normalization to final classification layer if enabled
        if self.use_weight_norm:
            self._apply_weight_normalization()
        
        # Log configuration
        logger = logging.getLogger(__name__)
        logger.info(f"Enhanced DirectionHead: scheme={direction_scheme}, num_classes={self.num_classes}, architecture={architecture}")
        logger.info(f"Anti-collapse: margin={self.use_margin}, type={self.margin_type}, dropout={self.dropout_rate}")
    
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
        """Build deep MLP with advanced normalization."""
        layers = []
        
        for i in range(len(self.hidden_dims) - 1):
            layers.extend([
                nn.Linear(self.hidden_dims[i], self.hidden_dims[i+1]),
                nn.LayerNorm(self.hidden_dims[i+1]),
                nn.GELU(),
                nn.Dropout(dropout * (0.5 ** i))  # Decreasing dropout
            ])
        
        # Final classification layer
        layers.append(nn.Linear(self.hidden_dims[-1], self.num_classes))
        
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
        # Ensure embed_dim is divisible by num_heads
        num_heads = 4
        embed_dim = self.hidden_dims[1]
        # Round to nearest multiple of num_heads
        if embed_dim % num_heads != 0:
            embed_dim = (embed_dim // num_heads) * num_heads
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(embed_dim)
        
        # Adjust dimension if needed
        if embed_dim != self.hidden_dims[1]:
            self.attention_proj = nn.Linear(self.hidden_dims[1], embed_dim)
            self.attention_proj_back = nn.Linear(embed_dim, self.hidden_dims[1])
        else:
            self.attention_proj = None
            self.attention_proj_back = None
        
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
                    # Use smaller initialization to prevent extreme logits
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if module.bias is not None:
                        # Initialize bias to zero for balanced predictions
                        nn.init.zeros_(module.bias)
                else:
                    # Hidden layers
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def _apply_weight_normalization(self):
        """Apply weight normalization to final classification layers."""
        # Find the final linear layer in each architecture
        if self.architecture == 'mlp':
            # Last layer in sequential
            for module in self.head.modules():
                if isinstance(module, nn.Linear) and module.out_features == self.num_classes:
                    # Apply weight normalization
                    self.head[-1] = weight_norm(module, name='weight', dim=0)
                    break
        elif self.architecture == 'attention':
            # Last layer in feature_aggregator
            for i, module in enumerate(self.feature_aggregator):
                if isinstance(module, nn.Linear) and module.out_features == self.num_classes:
                    self.feature_aggregator[i] = weight_norm(module, name='weight', dim=0)
                    break
        elif self.architecture == 'residual':
            # Last layer in classifier
            for i, module in enumerate(self.classifier):
                if isinstance(module, nn.Linear) and module.out_features == self.num_classes:
                    self.classifier[i] = weight_norm(module, name='weight', dim=0)
                    break
        elif self.architecture == 'hybrid':
            # Last layer in fusion
            for i, module in enumerate(self.fusion):
                if isinstance(module, nn.Linear) and module.out_features == self.num_classes:
                    self.fusion[i] = weight_norm(module, name='weight', dim=0)
                    break
    
    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with margin-based logit adjustment.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            labels: Optional labels for margin adjustment during training
            
        Returns:
            Raw logits of shape (batch_size, num_classes)
        """
        # Feature weighting
        if self.use_feature_weighting:
            x = x * torch.sigmoid(self.feature_weights)
        
        # Architecture-specific forward pass
        if self.architecture == 'mlp':
            features = self._forward_mlp(x)
        elif self.architecture == 'attention':
            features = self._forward_attention(x)
        elif self.architecture == 'residual':
            features = self._forward_residual(x)
        elif self.architecture == 'hybrid':
            features = self._forward_hybrid(x)
        
        # Apply margin-based adjustments if enabled
        if self.use_margin and self.training and labels is not None:
            logits = self._apply_margin(features, labels)
        else:
            logits = features
        
        # Adaptive temperature scaling
        if self.adaptive_temperature and self.training:
            # Scale temperature based on prediction entropy
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1, keepdim=True)
                max_entropy = math.log(self.num_classes)
                # Higher entropy -> lower temperature (less scaling)
                temp_scale = 1.0 + (1.0 - entropy / max_entropy)
                temperature = self.temperature_scaling * temp_scale.mean().item()
        else:
            temperature = self.temperature_scaling
        
        # Apply temperature scaling
        if temperature != 1.0:
            logits = logits / temperature
        
        # Logit centering and normalization
        if self.center_logits:
            mean = logits.mean(dim=-1, keepdim=True)
            std = logits.std(dim=-1, keepdim=True)
            logits = (logits - mean) / (std + self.logit_centering_eps)
        
        return logits
    
    def _apply_margin(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Apply margin-based adjustment to logits."""
        batch_size = features.size(0)
        
        if self.margin_type == 'cosine':
            # CosFace: Large Margin Cosine Loss
            # Normalize features and weights
            feat_norm = F.normalize(features, p=2, dim=1)
            
            # Get final layer weights (need to extract from architecture)
            if self.architecture == 'mlp':
                weight = self.head[-1].weight
            elif self.architecture == 'attention':
                weight = self.feature_aggregator[-1].weight
            elif self.architecture == 'residual':
                weight = self.classifier[-1].weight
            elif self.architecture == 'hybrid':
                weight = self.fusion[-1].weight
            
            weight_norm = F.normalize(weight, p=2, dim=1)
            
            # Compute cosine similarity
            cosine = torch.matmul(feat_norm, weight_norm.t())
            
            # Apply margin to correct class
            one_hot = F.one_hot(labels, self.num_classes).float()
            margin_cosine = cosine - one_hot * self.margin_value
            
            # Scale by temperature
            logits = margin_cosine * self.margin_scale
            
        elif self.margin_type == 'additive':
            # Additive margin (simpler but effective)
            logits = features
            one_hot = F.one_hot(labels, self.num_classes).float()
            # Subtract margin from correct class logits
            logits = logits - one_hot * self.margin_value * self.margin_scale
            
        elif self.margin_type == 'arcface':
            # ArcFace: Additive Angular Margin
            feat_norm = F.normalize(features, p=2, dim=1)
            
            if self.architecture == 'mlp':
                weight = self.head[-1].weight
            elif self.architecture == 'attention':
                weight = self.feature_aggregator[-1].weight
            elif self.architecture == 'residual':
                weight = self.classifier[-1].weight
            elif self.architecture == 'hybrid':
                weight = self.fusion[-1].weight
            
            weight_norm = F.normalize(weight, p=2, dim=1)
            
            # Compute cosine similarity
            cosine = torch.matmul(feat_norm, weight_norm.t())
            
            # Numerical stability
            cosine = torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
            
            # Convert to angle
            theta = torch.acos(cosine)
            
            # Add angular margin to correct class
            one_hot = F.one_hot(labels, self.num_classes).float()
            theta_m = theta + one_hot * self.margin_value
            
            # Convert back to cosine
            margin_cosine = torch.cos(theta_m)
            
            # Scale
            logits = margin_cosine * self.margin_scale
        else:
            logits = features
        
        return logits
    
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
        
        # Project to attention dimension if needed
        if self.attention_proj is not None:
            x_seq_proj = self.attention_proj(x_seq)
        else:
            x_seq_proj = x_seq
            
        attn_out, _ = self.self_attention(x_seq_proj, x_seq_proj, x_seq_proj)
        
        # Project back if needed
        if self.attention_proj_back is not None:
            attn_out = self.attention_proj_back(attn_out)
            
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
                          quantile_levels: Optional[List[float]] = None,
                          model_config: Optional[Dict[str, Any]] = None) -> nn.ModuleDict:
    """
    Create standardized prediction heads for financial models.
    
    Args:
        input_dim: Input feature dimension
        config: Model configuration
        forecast_horizon: Number of time steps to predict
        dropout: Dropout rate
        model_config: Model-specific configuration
        
    Returns:
        ModuleDict containing all prediction heads
    """
    heads = nn.ModuleDict()
    
    # Direction head (always included)
    # Use model-specific architecture if specified
    architecture = 'mlp'  # Default to simple MLP
    if model_config and 'direction_head_architecture' in model_config:
        architecture = model_config['direction_head_architecture']
    
    heads['direction'] = DirectionHead(input_dim, config, dropout, architecture=architecture)
    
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

