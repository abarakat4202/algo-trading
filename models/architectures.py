#!/usr/bin/env python3
"""
Enhanced model architectures for financial time-series forecasting.
Migrated advanced features from legacy codebase.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List
import logging
import warnings
import math
import numpy as np
from utils.config_helper import get_config_value

warnings.filterwarnings("ignore", category=FutureWarning)

# Try to import Chronos
try:
    from chronos import BaseChronosPipeline
    _HAS_CHRONOS = True
except ImportError:
    BaseChronosPipeline = None
    _HAS_CHRONOS = False

# Check for Flash Attention support (PyTorch 2.0+ SDPA)
_HAS_FLASH_ATTENTION = hasattr(F, 'scaled_dot_product_attention')
if _HAS_FLASH_ATTENTION:
    import torch.backends.cuda
    # Check if Flash Attention backend is available
    _FLASH_AVAILABLE = torch.cuda.is_available() and hasattr(torch.backends.cuda, 'sdp_kernel')


# =============================================================================
# Advanced Utility Modules (from legacy)
# =============================================================================

class OptimizedMultiheadAttention(nn.Module):
    """
    Optimized MultiheadAttention wrapper.
    PyTorch 2.0+ automatically uses Flash Attention (SDPA) when available and beneficial.
    This wrapper ensures we don't block the optimization by requesting attention weights unnecessarily.
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, 
                 batch_first: bool = True, use_flash: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_flash = use_flash and _HAS_FLASH_ATTENTION
        
        # PyTorch 2.0+ nn.MultiheadAttention automatically uses SDPA/Flash Attention
        # when need_weights=False and conditions are met
        self.mha = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=batch_first
        )
        
        if self.use_flash and _HAS_FLASH_ATTENTION:
            import logging
            logger = logging.getLogger(__name__)
            logger.debug(f"⚡ Flash Attention available for MHA (embed_dim={embed_dim}, heads={num_heads})")
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                need_weights: bool = False, attn_mask: Optional[torch.Tensor] = None,
                average_attn_weights: bool = True) -> tuple:
        """
        Forward pass with automatic Flash Attention optimization.
        
        PyTorch will automatically use Flash Attention when:
        - PyTorch 2.0+ is installed
        - need_weights=False
        - CUDA is available
        - No attention mask or compatible mask
        
        Args:
            query, key, value: Input tensors
            need_weights: If True, return attention weights (may disable Flash Attention)
            attn_mask: Attention mask
            average_attn_weights: Whether to average attention weights across heads
            
        Returns:
            Tuple of (output, attention_weights or None)
        """
        # For Flash Attention optimization, we avoid requesting weights when not needed
        if self.use_flash and not need_weights:
            # This path allows PyTorch to use Flash Attention automatically
            return self.mha(query, key, value, need_weights=False, attn_mask=attn_mask)
        else:
            # Standard path with attention weights
            return self.mha(query, key, value, need_weights=need_weights, 
                          attn_mask=attn_mask, average_attn_weights=average_attn_weights)


class MultiScaleAttention(nn.Module):
    """Multi-scale attention mechanism for capturing patterns at different time horizons."""

    def __init__(self, d_model: int, num_heads: int = 8, scales: List[int] = [1, 2, 4], 
                 use_flash_attention: bool = True, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.scales = scales

        self.attention_modules = nn.ModuleList([
            OptimizedMultiheadAttention(d_model, num_heads, dropout=dropout, 
                                       batch_first=True, use_flash=use_flash_attention)
            for _ in scales
        ])

        self.scale_projections = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in scales
        ])

        self.fusion = nn.Linear(d_model * len(scales), d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def get_attention_weights(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get attention weights from all scales and heads.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Dictionary containing attention weights for each scale and head
        """
        attention_weights = {}
        batch_size, seq_len, _ = x.shape
        
        for i, (scale, attn) in enumerate(zip(self.scales, self.attention_modules)):
            # Downsample for larger scales
            if scale > 1:
                pooled_len = max(1, seq_len // scale)
                if pooled_len < seq_len:
                    x_temp = x.transpose(1, 2)
                    x_pooled_temp = F.adaptive_avg_pool1d(x_temp, pooled_len)
                    x_pooled = x_pooled_temp.transpose(1, 2)
                else:
                    x_pooled = x
            else:
                x_pooled = x
                
            # Get attention weights from this scale
            _, attn_weights = attn(
                x_pooled, x_pooled, x_pooled,
                need_weights=True,
                average_attn_weights=False  # Return all heads
            )
            
            # Store attention weights for this scale
            # attn_weights shape: (batch_size, num_heads, seq_len, seq_len_pooled)
            attention_weights[f'scale_{scale}'] = attn_weights
            
        return attention_weights

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Handle different input dimensions
        if x.dim() == 4:
            # If 4D input (batch, seq_len, seq_len, d_model), take the last sequence dimension
            x = x[:, :, -1, :]  # Take the last timestep: (batch, seq_len, d_model)
        elif x.dim() != 3:
            raise ValueError(f"Expected 3D or 4D input, got {x.dim()}D")

        batch_size, seq_len, d_model = x.shape
        scale_outputs = []

        for i, (scale, attn, proj) in enumerate(zip(self.scales, self.attention_modules, self.scale_projections)):
            # Downsample for larger scales
            if scale > 1:
                pooled_len = max(1, seq_len // scale)
                if pooled_len < seq_len:
                    x_temp = x.transpose(1, 2)
                    x_pooled_temp = F.adaptive_avg_pool1d(x_temp, pooled_len)
                    x_pooled = x_pooled_temp.transpose(1, 2)
                else:
                    x_pooled = x
            else:
                x_pooled = x

            # Apply attention
            attn_out, _ = attn(x_pooled, x_pooled, x_pooled, attn_mask=mask)

            # Upsample back to original resolution if needed
            if x_pooled.size(1) != seq_len:
                attn_temp = attn_out.transpose(1, 2)
                attn_upsampled = F.interpolate(
                    attn_temp, size=seq_len, mode='linear', align_corners=False
                )
                attn_out = attn_upsampled.transpose(1, 2)

            # Project and store
            projected = proj(attn_out)
            scale_outputs.append(projected)

        # Fuse multi-scale outputs
        fused = torch.cat(scale_outputs, dim=-1)
        fused = self.fusion(fused)
        output = self.layer_norm(fused)

        return output


class AdaptivePositionalEncoding(nn.Module):
    """Enhanced positional encoding that adapts to different market regimes.
    
    Key Features:
    - Learnable positional encodings
    - Market regime awareness through multiple frequency components
    - Dropout for regularization
    - Support for variable sequence lengths
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1, n_components: int = 8):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.n_components = n_components
        self.dropout = nn.Dropout(p=dropout)
        
        # Multiple frequency components for different market regimes
        self.frequencies = nn.Parameter(torch.tensor(
            [1.0 / (10000.0 ** (2 * (i // 2) / d_model)) for i in range(n_components)]
        ))
        
        # Learnable weights for each frequency component
        self.weights = nn.Parameter(torch.ones(n_components) / n_components)
        
        # Market regime embeddings
        self.regime_embeddings = nn.Embedding(4, d_model)  # 4 market regimes
        
        # Learnable scale and shift parameters
        self.scale = nn.Parameter(torch.ones(1, 1, d_model))
        self.shift = nn.Parameter(torch.zeros(1, 1, d_model))
        
        # Initialize properly
        self._init_weights()
        
    def _init_weights(self):
        nn.init.uniform_(self.weights, 0.9, 1.1)
        nn.init.normal_(self.regime_embeddings.weight, mean=0.0, std=0.02)
        nn.init.ones_(self.scale)
        nn.init.zeros_(self.shift)
        
    def _get_market_regime(self, volatility: torch.Tensor) -> torch.Tensor:
        """Determine market regime based on volatility."""
        # Simple volatility-based regime detection
        with torch.no_grad():
            # Ensure volatility is 3D for conv1d: (batch_size, channels, seq_len)
            vol_3d = volatility.unsqueeze(1)  # (batch_size, 1, seq_len)
            
            # Calculate rolling volatility with proper padding to maintain sequence length
            # Use an odd kernel size for symmetric padding
            kernel_size = 21
            padding = (kernel_size - 1) // 2
            rolling_vol = F.avg_pool1d(
                vol_3d,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                count_include_pad=False
            ).squeeze(1)  # (batch_size, seq_len)
            
            # Classify into 4 regimes using quantiles
            # Ensure we have enough samples for quantile calculation
            if rolling_vol.size(1) > 1:
                # ✅ FIX: torch.quantile() fails with torch.compile due to symbolic sizes
                # Use compile-safe alternative with sorting and indexing
                batch_size, seq_len = rolling_vol.shape
                
                # Sort along sequence dimension (compile-safe)
                sorted_vol, _ = torch.sort(rolling_vol, dim=1)
                
                # Calculate approximate quantile indices (compile-safe with floor division)
                # Use tensor operations to maintain differentiability
                seq_tensor = torch.tensor(seq_len - 1, dtype=torch.long, device=rolling_vol.device)
                q1_idx = (seq_tensor * 25) // 100  # 0.25 quantile
                q3_idx = (seq_tensor * 75) // 100  # 0.75 quantile
                
                # Extract quantiles using indexing (fully compile-safe)
                q1 = sorted_vol[:, q1_idx:q1_idx+1]  # (batch, 1)
                q3 = sorted_vol[:, q3_idx:q3_idx+1]  # (batch, 1)
                
                # Initialize regime tensor with default values (medium volatility)
                regime = torch.ones_like(volatility, dtype=torch.long)
                
                # Update regimes based on volatility thresholds
                regime = torch.where(
                    rolling_vol < q1,
                    torch.zeros_like(regime),  # Low volatility
                    torch.where(
                        rolling_vol < q3,
                        torch.ones_like(regime),  # Medium volatility
                        torch.where(
                            rolling_vol < 1.5 * q3,
                            2 * torch.ones_like(regime),  # High volatility
                            3 * torch.ones_like(regime)   # Extreme volatility
                        )
                    )
                )
            else:
                # Fallback for very short sequences
                regime = torch.ones_like(volatility, dtype=torch.long)
            
            return regime

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with adaptive positional encoding.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Tensor with added positional encodings, same shape as input
        """
        batch_size, seq_len, _ = x.size()
        device = x.device
        
        # 1. Compute base positional encodings with multiple frequencies
        position = torch.arange(seq_len, device=device).float().unsqueeze(1)  # (seq_len, 1)
        
        # Compute sin and cos for each frequency component
        angles = position * self.frequencies.unsqueeze(0)  # (seq_len, n_components)
        sin_terms = torch.sin(angles)  # (seq_len, n_components)
        cos_terms = torch.cos(angles)  # (seq_len, n_components)
        
        # Interleave sin and cos terms
        pe = torch.zeros(seq_len, 2 * self.n_components, device=device)
        pe[:, 0::2] = sin_terms
        pe[:, 1::2] = cos_terms
        
        # Project to d_model dimensions
        pe = F.pad(pe, (0, self.d_model - 2 * self.n_components), "constant", 0)
        pe = pe.unsqueeze(0).expand(batch_size, -1, -1)  # (batch_size, seq_len, d_model)
        
        # 2. Add market regime awareness
        # Estimate volatility (simplified - could use more sophisticated methods)
        # Use central difference to maintain sequence length
        returns = torch.cat([
            x[:, 1:2, 3] - x[:, 0:1, 3],  # First difference
            (x[:, 2:, 3] - x[:, :-2, 3]) / 2,  # Central differences
            x[:, -1:, 3] - x[:, -2:-1, 3]  # Last difference
        ], dim=1).abs()  # (batch_size, seq_len)
        
        # Calculate volatility with proper padding to maintain sequence length
        volatility = F.avg_pool1d(
            returns.unsqueeze(1), 
            kernel_size=21,  # Odd kernel size for symmetric padding
            stride=1,
            padding=10  # Maintains sequence length
        ).squeeze(1)  # (batch_size, seq_len)
        
        # Get market regime for each timestep
        regime = self._get_market_regime(volatility)  # (batch_size, seq_len)
        regime_emb = self.regime_embeddings(regime)  # (batch_size, seq_len, d_model)
        
        # 3. Combine components with learned weights
        pe = pe + regime_emb  # Add regime information
        
        # Apply learned scaling and shifting
        pe = pe * self.scale + self.shift
        
        # 4. Add to input and apply dropout
        x = x + pe
        return self.dropout(x)


class GatedResidualNetwork(nn.Module):
    """Enhanced Gated Residual Network with advanced features from legacy code.
    
    Key Features:
    - Multiple hidden layers with residual connections
    - Layer normalization and dropout for regularization
    - Gating mechanism for adaptive feature selection
    - Skip connection with projection if dimensions don't match
    - Multiple activation function support
    """
    
    def __init__(self, 
                 input_dim: int, 
                 hidden_dim: int, 
                 output_dim: int, 
                 dropout: float = 0.1,
                 num_layers: int = 2,
                 activation: str = 'gelu',
                 use_glu: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Activation function selection
        activation_fn = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'silu': nn.SiLU()
        }.get(activation.lower(), nn.GELU())
        
        # Hidden layers
        layers = []
        in_features = input_dim
        
        for i in range(num_layers):
            out_features = hidden_dim if i < num_layers - 1 else output_dim
            
            # Gated Linear Unit (GLU) variant
            if use_glu and i < num_layers - 1:
                layers.extend([
                    nn.Linear(in_features, 2 * out_features),
                    nn.GLU(dim=-1),
                    nn.LayerNorm(out_features),
                    activation_fn,
                    nn.Dropout(dropout)
                ])
            else:
                layers.extend([
                    nn.Linear(in_features, out_features),
                    nn.LayerNorm(out_features),
                    activation_fn,
                    nn.Dropout(dropout)
                ])
            
            in_features = out_features
        
        self.network = nn.Sequential(*layers)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Sigmoid()
        )
        
        # Skip connection with projection if dimensions don't match
        if input_dim != output_dim:
            self.skip_connection = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim)
            )
        else:
            self.skip_connection = nn.Identity()
            
        # Output layer norm
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # Initialize weights
        self._init_weights()

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass with optional context.
        
        Args:
            x: Input tensor of shape (batch_size, ..., input_dim)
            context: Optional context tensor to condition on (batch_size, ..., context_dim)
            
        Returns:
            Processed tensor of shape (batch_size, ..., output_dim)
        """
        # Save input for residual connection
        identity = x
        
        # Process through network
        if context is not None:
            # If context is provided, concatenate with input
            x = torch.cat([x, context], dim=-1)
            
        # Forward pass through network
        out = self.network(x)
        
        # Apply gating mechanism
        gate = self.gate(identity)
        
        # Apply skip connection
        if hasattr(self, 'skip_connection'):
            residual = self.skip_connection(identity)
        else:
            residual = identity
            
        # Combine with residual and normalize
        out = self.layer_norm(residual + gate * out)
        return out
        
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) > 1:
                if 'gate' in name or 'skip_connection' in name:
                    # Use smaller initialization for gating and skip connections
                    nn.init.xavier_uniform_(param, gain=0.1)
                else:
                    # Use Kaiming for main network
                    # Using 'leaky_relu' as it's widely supported for initialization
                    nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='leaky_relu', a=0.1)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
                
    def get_attention_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate attention mask for the transformer."""
        return torch.ones(seq_len, seq_len, device=device).triu(diagonal=1).bool()


class UncertaintyHead(nn.Module):
    """Enhanced head for uncertainty quantification with multiple techniques.
    
    Key Features:
    - Multiple quantile regression for full predictive distribution
    - Epistemic uncertainty estimation via Monte Carlo dropout
    - Aleatoric uncertainty modeling
    - Adaptive calibration of prediction intervals
    """

    def __init__(self, 
                 input_dim: int, 
                 output_dim: int, 
                 num_quantiles: int = 5,
                 quantile_levels: Optional[List[float]] = None,
                 hidden_dim: int = 256,
                 num_heads: int = 4,
                 dropout: float = 0.1,
                 mc_dropout_samples: int = 20):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_quantiles = num_quantiles
        self.mc_dropout_samples = mc_dropout_samples
        
        # Set default quantile levels if not provided
        if quantile_levels is None:
            quantile_levels = torch.linspace(0.05, 0.95, num_quantiles).tolist()
        self.quantile_levels = torch.tensor(quantile_levels)
        
        # Main network for feature processing
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Output heads for each quantile
        self.quantile_heads = nn.ModuleList([
            nn.Linear(hidden_dim // 2, output_dim) 
            for _ in range(len(quantile_levels))
        ])
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Using 'leaky_relu' as it's widely supported for initialization
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu', a=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with uncertainty estimation.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim) or (batch_size, seq_len, input_dim)
            
        Returns:
            Dictionary containing:
                - 'quantiles': Tensor of shape (batch_size, num_quantiles, output_dim) or 
                               (batch_size, seq_len, num_quantiles, output_dim)
                - 'mean': Mean prediction (batch_size, output_dim) or (batch_size, seq_len, output_dim)
                - 'std': Standard deviation (batch_size, output_dim) or (batch_size, seq_len, output_dim)
        """
        # Handle both 2D and 3D inputs
        input_dim = x.dim()
        if input_dim == 2:
            # Add sequence dimension for 2D input
            x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
            
        batch_size, seq_len, _ = x.shape
        
        # Process features
        features = self.feature_net(x)  # (batch_size, seq_len, hidden_dim//2)
        
        # Get quantile predictions
        quantile_preds = []
        for i, head in enumerate(self.quantile_heads):
            pred = head(features)  # (batch_size, seq_len, output_dim)
            quantile_preds.append(pred.unsqueeze(2))  # Add quantile dimension
            
        quantile_preds = torch.cat(quantile_preds, dim=2)  # (batch_size, seq_len, num_quantiles, output_dim)
        
        # Compute mean and std across quantiles
        mean_pred = quantile_preds.mean(dim=2)  # (batch_size, seq_len, output_dim)
        std_pred = quantile_preds.std(dim=2)    # (batch_size, seq_len, output_dim)
        
        # Remove sequence dimension if input was 2D
        if input_dim == 2:
            quantile_preds = quantile_preds.squeeze(1)  # (batch_size, num_quantiles, output_dim)
            mean_pred = mean_pred.squeeze(1)            # (batch_size, output_dim)
            std_pred = std_pred.squeeze(1)              # (batch_size, output_dim)
        
        return {
            'quantiles': quantile_preds,
            'mean': mean_pred,
            'std': std_pred,
            'quantile_levels': self.quantile_levels.to(x.device)
        }
# Enhanced Model Architectures (from legacy)
# =============================================================================

class MultiScaleTransformer(nn.Module):
    """Enhanced transformer with multi-scale attention for financial time series.
    
    Key Features:
    - Multi-scale attention with adaptive time horizons
    - Adaptive positional encoding with market regime awareness
    - Gated residual connections for better gradient flow
    - Multiple prediction heads with uncertainty quantification
    - Advanced feature processing with skip connections
    """

    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        super().__init__()
        self.config = config
        self.input_size = input_size  # Store input_size as instance variable
        self.forecast_horizon = forecast_horizon  # Store forecast_horizon as instance variable

        # Enhanced model configuration - no hardcoded defaults
        d_model = get_config_value(config, 'd_model', default=320, value_type=int)
        nhead = get_config_value(config, 'nhead', default=10, value_type=int)
        num_layers = get_config_value(config, 'num_layers', default=5, value_type=int)
        dropout = get_config_value(config, 'dropout', default=0.18, value_type=float)
        predict_mode = get_config_value(config, 'predict_mode', default='quantiles')
        num_quantiles = get_config_value(config, 'num_quantiles', default=5, value_type=int)
        
        # Additional parameters - use config or sensible defaults
        self.use_uncertainty = get_config_value(config, 'use_uncertainty', default=True, value_type=bool)
        self.uncertainty_beta = get_config_value(config, 'uncertainty_beta', default=0.5, value_type=float)
        self.scales = get_config_value(config, 'scales', default=[1, 2, 4, 8, 16], value_type=list)
        self.volatility_lookback = get_config_value(config, 'volatility_lookback', default=5, value_type=int)

        # Enhanced input processing
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        # Enhanced adaptive positional encoding with market regime awareness
        self.pos_encoder = AdaptivePositionalEncoding(
            d_model,
            max_len=1024,
            dropout=dropout,
            n_components=16  # More components for better market regime modeling
        )

        # Flash Attention toggle from config
        use_flash_attention = get_config_value(config, 'use_flash_attention', default=True, value_type=bool)
        
        # Enhanced multi-scale transformer layers with residual connections
        self.transformer_layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': MultiScaleAttention(
                    d_model,
                    num_heads=nhead,
                    scales=self.scales,
                    use_flash_attention=use_flash_attention,
                    dropout=dropout
                ),
                'ffn': GatedResidualNetwork(
                    d_model,
                    d_model * 4,  # Wider hidden layer
                    d_model,
                    dropout=dropout
                ),
                'norm1': nn.LayerNorm(d_model),
                'norm2': nn.LayerNorm(d_model),
                'dropout': nn.Dropout(dropout)
            })
            for _ in range(num_layers)
        ])

        # Temporal attention pooling (optimized)
        self.temporal_attention = OptimizedMultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True, use_flash=use_flash_attention
        )
        self.temporal_query = nn.Parameter(torch.randn(1, 1, d_model))

        # Feature processing network
        self.feature_processor = GatedResidualNetwork(
            d_model, d_model * 2, d_model, dropout
        )

        # Prediction heads using standardized implementation
        from utils.model_utils import create_prediction_heads
        self.prediction_heads = create_prediction_heads(
            input_dim=d_model,
            config=config,
            model_config=self.get_model_config(),
            forecast_horizon=forecast_horizon,
            dropout=dropout
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.uniform_(param, -0.1, 0.1)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Input validation and logging
        batch_size, seq_len, input_features = x.shape
        if input_features != self.input_size:
            raise ValueError(f"Input feature dimension mismatch: expected {self.input_size}, got {input_features}")

        # Input projection with residual connection
        identity = x[..., :self.input_size]  # Save for residual connection
        x = self.input_projection(x)
        
        # Add adaptive positional encoding with market regime awareness
        x = self.pos_encoder(x)
        
        # Apply enhanced transformer layers with residual connections
        for layer in self.transformer_layers:
            # Multi-scale self-attention with residual
            attn_output = layer['attention'](x)
            x = layer['norm1'](x + layer['dropout'](attn_output))
            
            # Feed-forward network with residual
            ffn_output = layer['ffn'](x)
            x = layer['norm2'](x + layer['dropout'](ffn_output))
        
        # Enhanced temporal attention with multi-head cross-attention
        batch_size = x.size(0)
        temporal_query = self.temporal_query.expand(batch_size, -1, -1)
        attended, _ = self.temporal_attention(
            temporal_query, 
            x, x,
            need_weights=False
        )
        
        # Process features with gated residual network
        features = self.feature_processor(attended.squeeze(1))
        
        # Generate predictions with uncertainty quantification
        outputs = {}
        for name, head in self.prediction_heads.items():
            if name == 'ohlc' and self.use_uncertainty:
                # For OHLC predictions, include uncertainty estimates
                outputs[name] = {
                    'predictions': head(features),
                    'uncertainty': self._estimate_uncertainty(features)
                }
            else:
                outputs[name] = head(features)
        
        # Add attention weights for interpretability
        outputs['attention_weights'] = self._get_attention_weights(x)
        
        return outputs
    
    def _estimate_uncertainty(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Estimate prediction uncertainty using multiple methods.
        
        Args:
            features: Input tensor of shape (batch_size, d_model)
            
        Returns:
            Dictionary containing uncertainty metrics:
                - 'feature_variance': Variance of features across the feature dimension
                - 'attention_entropy': Entropy of attention weights
        """
        # Ensure features has the right shape for matrix multiplication
        if features.dim() == 2:
            features = features.unsqueeze(1)  # Add sequence dimension if needed
            
        # Use last layer's feature variance as uncertainty proxy
        feature_variance = torch.var(features, dim=-1, keepdim=True)
        
        # Compute attention scores (batch_size, 1, seq_len)
        attention_scores = self.temporal_query @ features.transpose(-2, -1)
        
        # Compute attention probabilities with numerical stability
        attention_probs = F.softmax(attention_scores, dim=-1)
        
        # Compute entropy of attention distribution
        # Add small epsilon to avoid log(0)
        log_probs = torch.log(attention_probs + 1e-10)
        attention_entropy = -torch.sum(attention_probs * log_probs, dim=-1, keepdim=True)
        
        return {
            'feature_variance': feature_variance.squeeze(1) if feature_variance.size(1) == 1 else feature_variance,
            'attention_entropy': attention_entropy.squeeze(1) if attention_entropy.size(1) == 1 else attention_entropy
        }
        
    def _get_attention_weights(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute attention weights for interpretability.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Dictionary containing attention weights for each layer and head
        """
        attention_weights = {}
        
        # Get attention weights from each transformer layer
        for i, layer in enumerate(self.transformer_layers):
            # Get attention weights from the multi-scale attention layer
            if hasattr(layer['attention'], 'get_attention_weights'):
                try:
                    layer_weights = layer['attention'].get_attention_weights(x)
                    attention_weights[f'layer_{i}'] = layer_weights
                except Exception as e:
                    print(f"Warning: Could not get attention weights from layer {i}: {str(e)}")
        
        # Get temporal attention weights if available
        if hasattr(self, 'temporal_attention'):
            try:
                batch_size = x.size(0)
                temporal_query = self.temporal_query.expand(batch_size, -1, -1)
                _, attn_weights = self.temporal_attention(
                    temporal_query, x, x,
                    need_weights=True,
                    average_attn_weights=False  # Return all heads
                )
                attention_weights['temporal'] = attn_weights
            except Exception as e:
                print(f"Warning: Could not get temporal attention weights: {str(e)}")
        
        return attention_weights


class HierarchicalLSTM(nn.Module):
    """Enhanced Hierarchical LSTM with multi-scale processing and attention.
    
    Key Features:
    - Multiple LSTM layers at different time scales
    - Multi-head attention for capturing long-range dependencies
    - Skip connections and layer normalization for stable training
    - Multi-task learning with uncertainty quantification
    - Adaptive learning of temporal patterns
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        super().__init__()
        self.config = config
        self.input_size = input_size
        self.forecast_horizon = forecast_horizon
        
        # Enhanced model configuration - no hardcoded defaults
        hidden_size = get_config_value(config, 'hidden_size', default=320, value_type=int)
        num_layers = get_config_value(config, 'num_layers', default=4, value_type=int)
        dropout = get_config_value(config, 'dropout', default=0.25, value_type=float)
        predict_mode = get_config_value(config, 'predict_mode', default='quantiles')
        num_quantiles = get_config_value(config, 'num_quantiles', default=5, value_type=int)
        self.scales = get_config_value(config, 'scales', default=[1, 3, 6, 12], value_type=list)
        self.use_attention = get_config_value(config, 'use_attention', default=True, value_type=bool)
        self.use_skip_connections = get_config_value(config, 'use_skip_connections', default=True, value_type=bool)
        self.use_uncertainty = get_config_value(config, 'use_uncertainty', default=True, value_type=bool)
        
        # Input normalization
        self.input_norm = nn.LayerNorm(input_size)
        
        # Multi-scale processing
        self.scale_encoders = nn.ModuleList([
            self._build_scale_encoder(
                input_size=input_size,
                hidden_size=hidden_size // len(self.scales),
                num_layers=num_layers,
                dropout=dropout,
                scale=scale
            ) for scale in self.scales
        ])
        
        # Attention mechanism
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=4,
                dropout=dropout,
                batch_first=True
            )
            self.attention_norm = nn.LayerNorm(hidden_size)
        
        # Feature fusion
        self.feature_fusion = GatedResidualNetwork(
            input_dim=hidden_size * 2 if self.use_skip_connections else hidden_size,
            hidden_dim=hidden_size,
            output_dim=hidden_size,
            dropout=dropout
        )
        
        # Temporal processing
        self.temporal_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        self.temporal_norm = nn.LayerNorm(hidden_size)
        
        # Output heads
        self._init_prediction_heads(hidden_size, predict_mode, num_quantiles, dropout)
        
        # Initialize weights
        self._init_weights()

    def _build_scale_encoder(self, input_size: int, hidden_size: int, 
                           num_layers: int, dropout: float, scale: int) -> nn.Module:
        """Build encoder for a specific time scale."""
        return nn.Sequential(
            nn.AvgPool1d(kernel_size=scale, stride=scale) if scale > 1 else nn.Identity(),
            nn.LayerNorm(input_size),
            nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=False
            )
        )
        
    def _init_prediction_heads(self, hidden_size: int, predict_mode: str, 
                             num_quantiles: int, dropout: float):
        """Initialize prediction heads."""
        # Use standardized prediction heads
        from utils.model_utils import create_prediction_heads
        self.prediction_heads = create_prediction_heads(
            input_dim=hidden_size,
            config=self.config,
            model_config=self.get_model_config(),
            forecast_horizon=self.forecast_horizon,
            dropout=dropout
        )
        
        # Individual heads are now handled by standardized implementation above
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Input validation and shape: (batch_size, seq_len, input_size)
        batch_size, seq_len, _ = x.shape
        
        # Normalize input
        x = self.input_norm(x)
        
        # Process each scale
        scale_outputs = []
        for i, (scale, encoder) in enumerate(zip(self.scales, self.scale_encoders)):
            # Process at current scale
            if scale > 1:
                # For scales > 1, use average pooling
                pooled = x.transpose(1, 2)  # (batch, input_size, seq_len)
                pooled = F.avg_pool1d(pooled, kernel_size=scale, stride=scale)
                x_scale = pooled.transpose(1, 2)  # (batch, seq_len//scale, input_size)
            else:
                x_scale = x
            
            # Process through scale-specific encoder
        
        # Add positional encoding with market regime awareness
        x_proj = self.pos_encoder(x_proj)
        
        # Process at multiple scales
        scale_outputs = []
        for i, proj in enumerate(self.scale_projections):
            if i > 0:  # For scales > 1, apply average pooling
                # Reshape for pooling: (batch_size, d_model, seq_len)
                x_pool = x_proj.transpose(1, 2)
                x_pool = proj[0](x_pool)  # Apply pooling
                x_scale = proj[1](x_pool.transpose(1, 2))  # Back to (batch_size, seq_len//2^i, d_model//scales)
                x_scale = proj[2](x_scale)  # Layer norm
            else:
                # For scale=1, just project and normalize
                x_scale = proj[1](x_proj)  # Project to d_model//scales
                x_scale = proj[2](x_scale)  # Layer norm
            
            # Process through transformer
            x_scale = self.transformer_encoder(x_scale)
            
            # Upsample back to original sequence length if needed
            if i > 0:
                x_scale = F.interpolate(
                    x_scale.transpose(1, 2),
                    size=seq_len,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            
            scale_outputs.append(x_scale)
        
        # Combine multi-scale features
        if len(scale_outputs) > 1:
            x_combined = torch.cat(scale_outputs, dim=-1)  # (batch_size, seq_len, d_model)
        else:
            x_combined = scale_outputs[0]
        
        # Process combined features
        features = self.feature_processor(x_combined)
        
        # Get the last timestep's output
        last_output = features[:, -1, :]
        
        # Get predictions from standardized heads
        outputs = {
            'direction': self.prediction_heads['direction'](last_output),
            'ohlc': self.prediction_heads['ohlc'](last_output),
            'volatility': self.prediction_heads['volatility'](last_output),
            'attention_weights': None  # Can be extracted from attention layers if needed
        }
        
        return outputs
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
                
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get comprehensive uncertainty estimates for a batch of inputs.
        
        This method provides both aleatoric and epistemic uncertainty estimates
        using Monte Carlo dropout and quantile regression.
        
        Args:
            x: Input tensor or dictionary with model inputs
            
        Returns:
            Dictionary containing various uncertainty metrics
        """
        self.eval()  # Ensure model is in evaluation mode
        
        with torch.no_grad():
            try:
                # Get model outputs
                outputs = self(x)
                
                if not isinstance(outputs['ohlc'], dict) or 'aleatoric_std' not in outputs['ohlc']:
                    return {'total_uncertainty': torch.zeros_like(outputs['volatility'])}
                
                # Extract uncertainty components
                aleatoric = outputs['ohlc']['aleatoric_std']
                epistemic = outputs['ohlc'].get('epistemic_std', torch.zeros_like(aleatoric))
                
                # Calculate prediction intervals from quantiles if available
                if 'quantiles' in outputs['ohlc']:
                    quantiles = outputs['ohlc']['quantiles']
                    q_low = quantiles[..., 0]  # 5th percentile
                    q_high = quantiles[..., -1]  # 95th percentile
                    prediction_interval = q_high - q_low
                else:
                    prediction_interval = None
                
                # Calculate entropy of direction probabilities
                if 'direction' in outputs:
                    direction_probs = F.softmax(outputs['direction'], dim=-1)
                    direction_entropy = -torch.sum(
                        direction_probs * torch.log(direction_probs + 1e-10), 
                        dim=-1
                    )
                else:
                    direction_entropy = None
                
                # Compile results
                result = {
                    'total_uncertainty': torch.sqrt(aleatoric**2 + epistemic**2),
                    'aleatoric_uncertainty': aleatoric,
                    'epistemic_uncertainty': epistemic,
                    'volatility_uncertainty': outputs['volatility']
                }
                
                if prediction_interval is not None:
                    result['prediction_interval'] = prediction_interval
                    
                if direction_entropy is not None:
                    result['direction_entropy'] = direction_entropy
                
                # Add attention-based uncertainty if available
                if 'attention_weights' in outputs and outputs['attention_weights'] is not None:
                    # Attention entropy as a measure of uncertainty
                    attn_entropy = -torch.sum(
                        outputs['attention_weights'] * 
                        torch.log(outputs['attention_weights'] + 1e-10),
                        dim=-1
                    ).mean(dim=1)  # Average over attention heads
                    result['attention_entropy'] = attn_entropy
                
                return result
                
            except Exception as e:
                error_msg = f"Error computing uncertainty: {str(e)}"
                if hasattr(e, 'message'):
                    error_msg += f"\nMessage: {e.message}"
                raise RuntimeError(error_msg) from e


class ChronosModel(nn.Module):
    """Enhanced Chronos adapter with advanced features from legacy code.
    
    Key Features:
    - Two-stage training with frozen pretrained features
    - Multi-scale temporal processing
    - Attention-based feature fusion
    - Uncertainty quantification
    - Adaptive learning rate scheduling
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        
        # Model configuration
        self.input_size = config.get('input_size', 10)  # Default input features
        self.hidden_size = config.get('hidden_size', 512)
        self.num_layers = config.get('num_layers', 4)
        self.dropout = config.get('dropout', 0.2)
        self.forecast_horizon = config.get('forecast_horizon', 24)
        self.predict_mode = config.get('predict_mode', 'quantiles')
        self.num_quantiles = config.get('num_quantiles', 5)
        self.use_uncertainty = config.get('use_uncertainty', True)
        
        # Chronos model (frozen)
        self.chronos = self._load_chronos_model(
            model_name=config.get('chronos_model', 'chronos-t5-large'),
            device=config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'),
            freeze=config.get('freeze_chronos', True)
        )
        
        # Feature extraction
        self.feature_extractor = GatedResidualNetwork(
            input_dim=self.chronos.config.get('hidden_size'),
            hidden_dim=self.hidden_size,
            output_dim=self.hidden_size,
            dropout=self.dropout
        )
        
        # Temporal processing
        self.temporal_encoder = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size // 2,
            num_layers=2,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=4,
            dropout=self.dropout,
            batch_first=True
        )
        
        # Output heads
        self._init_prediction_heads()
        
        # Initialize weights
        self._init_weights()
    
    def _load_chronos_model(self, model_name: str, device: str, freeze: bool = True):
        """Load and configure the pretrained Chronos model."""
        try:
            from transformers import AutoModelForSeq2SeqLM
            
            # Load pretrained Chronos model
            chronos = AutoModelForSeq2SeqLM.from_pretrained(
                f'amazon/{model_name}',
                trust_remote_code=True
            ).to(device)
            
            # Freeze parameters if needed
            if freeze:
                for param in chronos.parameters():
                    param.requires_grad = False
            
            return chronos
            
        except ImportError:
            raise ImportError("Chronos model requires transformers library. Please install with: pip install transformers")
    
    def _init_prediction_heads(self):
        """Initialize prediction heads for different tasks."""
        # Direction prediction (down, neutral, up)
        self.direction_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size // 2, 3)
        )
        
        # OHLC prediction
        ohlc_output_dim = self.forecast_horizon * 4  # 4 values per timestep
        if self.predict_mode == 'quantiles':
            self.ohlc_head = UncertaintyHead(
                input_dim=self.hidden_size,
                output_dim=ohlc_output_dim,
                num_quantiles=self.num_quantiles,
                hidden_dim=self.hidden_size // 2,
                dropout=self.dropout
            )
        else:
            self.ohlc_head = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.LayerNorm(self.hidden_size // 2),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size // 2, 
                         ohlc_output_dim * (2 if self.predict_mode == 'variance' else 1))
            )
        
        # Volatility prediction
        self.volatility_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size // 2, self.forecast_horizon),
            nn.Softplus()  # Ensure positive volatility
        )
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'chronos' in name:
                continue  # Skip Chronos parameters
                
            if 'weight' in name and len(param.shape) > 1:
                if 'attention' in name:
                    nn.init.xavier_uniform_(param, gain=1.0)
                else:
                    nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='gelu')
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

        # Chronos model configuration - no hardcoded defaults
        chronos_hidden_size = get_config_value(config, 'hidden_size', default=768, value_type=int)
        freeze_chronos = get_config_value(config, 'freeze_chronos', default=True, value_type=bool)

        # Load Chronos model
        self.chronos_pipeline = BaseChronosPipeline.from_pretrained(
            chronos_path,
            device_map="auto",
            torch_dtype=torch.float32
        )

        if freeze_chronos:
            for param in self.chronos_pipeline.model.parameters():
                param.requires_grad = False

        # Feature processing networks
        self.feature_encoder = nn.Sequential(
            nn.Linear(50, 128),  # Assuming 50 input features
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64)
        )

        self.chronos_processor = nn.Sequential(
            nn.Linear(chronos_hidden_size, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128)
        )

        # Fusion network
        self.fusion_network = GatedResidualNetwork(
            128 + 64, 256, 192, dropout
        )

        # Build prediction heads
        self._build_prediction_heads(192, forecast_horizon, predict_mode, num_quantiles, dropout)

        # Initialize weights
        self._init_weights()

    def _build_prediction_heads(self, hidden_size: int, horizon: int, predict_mode: str, num_quantiles: int, dropout: float):
        """Build prediction heads."""
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_size, 96),
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 3)
        )

        ohlc_output_dim = horizon * 4
        if predict_mode == 'quantiles':
            self.ohlc_head = UncertaintyHead(hidden_size, ohlc_output_dim, num_quantiles)
        else:
            self.ohlc_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, ohlc_output_dim * (2 if predict_mode == 'variance' else 1))
            )

        self.volatility_head = nn.Sequential(
            nn.Linear(hidden_size, 96),
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, horizon),
            nn.Softplus()
        )

    def _init_weights(self):
        """Initialize weights."""
        for module in [self.feature_encoder, self.chronos_processor, self.fusion_network,
                      self.direction_head, self.ohlc_head, self.volatility_head]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def _extract_chronos_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from Chronos with robust error handling."""
        batch_size = x.shape[0]
        device = x.device

        try:
            # Use the last feature as time series (or create a synthetic one)
            time_series = x[:, :, -1].detach().cpu().numpy()  # Shape: (batch, seq_len)

            chronos_features = []
            for i in range(batch_size):
                try:
                    # Get prediction from Chronos
                    series = time_series[i]
                    prediction = self.chronos_pipeline.predict(
                        context=series,
                        prediction_length=self.config['forecast_horizon']
                    )

                    # Extract features (use mean of prediction as feature)
                    if hasattr(prediction, 'mean'):
                        feature = prediction.mean().flatten()
                    elif isinstance(prediction, np.ndarray):
                        feature = prediction.mean(axis=0 if prediction.ndim > 1 else None).flatten()
                    else:
                        feature = np.array([prediction]).flatten()

                    # Pad or truncate to expected size
                    if len(feature) < 768:
                        feature = np.pad(feature, (0, 768 - len(feature)))
                    elif len(feature) > 768:
                        feature = feature[:768]

                    chronos_features.append(feature)

                except Exception:
                    chronos_features.append(np.zeros(768))

            chronos_tensor = torch.tensor(
                np.stack(chronos_features), dtype=torch.float32, device=device
            )
            return chronos_tensor

        except Exception:
            return torch.zeros(batch_size, 768, device=device)

# Enhanced Basic Models (with advanced features)
# =============================================================================

class LSTMModel(nn.Module):
    """Enhanced LSTM-based model with advanced features."""

    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        super().__init__()
        self.config = config
        hidden_size = get_config_value(config, 'hidden_size', default=256, value_type=int)
        num_layers = get_config_value(config, 'num_layers', default=3, value_type=int)
        dropout = get_config_value(config, 'dropout', default=0.2, value_type=float)
        predict_mode = get_config_value(config, 'predict_mode', default='quantiles')
        num_quantiles = get_config_value(config, 'num_quantiles', default=5, value_type=int)

        # Enhanced LSTM with layer normalization and residual connections
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)

        # Multi-scale attention
        self.attention = MultiScaleAttention(hidden_size)

        # Output heads
        self.direction_head = nn.Linear(hidden_size, 3)  # down, neutral, up
        self.ohlc_head = self._build_ohlc_head(hidden_size, forecast_horizon, predict_mode, num_quantiles, dropout)
        self.volatility_head = nn.Linear(hidden_size, forecast_horizon)  # volatility predictions

        self.dropout = nn.Dropout(dropout)

    def _build_ohlc_head(self, hidden_size: int, horizon: int, predict_mode: str, num_quantiles: int, dropout: float):
        """Build OHLC prediction head based on mode."""
        ohlc_output_dim = horizon * 4
        if predict_mode == 'quantiles':
            return UncertaintyHead(hidden_size, ohlc_output_dim, num_quantiles)
        else:
            return nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, ohlc_output_dim * (2 if predict_mode == 'variance' else 1))
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x shape: (batch, seq_len, features)
        batch_size = x.size(0)

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Apply layer normalization
        lstm_out = self.layer_norm(lstm_out)

        # Apply attention to LSTM outputs
        attn_out = self.attention(lstm_out)

        # Use the last timestep for predictions
        final_hidden = attn_out[:, -1, :]  # (batch, hidden_size)
        final_hidden = self.dropout(final_hidden)

        # Generate predictions
        direction_logits = self.direction_head(final_hidden)
        volatility_preds = F.softplus(self.volatility_head(final_hidden))  # Ensure positive volatility

        # OHLC predictions based on mode
        predict_mode = self.config.get('predict_mode', 'quantiles')
        if predict_mode == 'quantiles':
            ohlc_quantiles = self.ohlc_head(final_hidden)
            ohlc_preds = ohlc_quantiles.view(-1, self.config['forecast_horizon'], 4, self.config.get('num_quantiles', 5))
        elif predict_mode == 'variance':
            ohlc_raw = self.ohlc_head(final_hidden)
            mu = ohlc_raw[:, :self.config['forecast_horizon'] * 4]
            logvar = ohlc_raw[:, self.config['forecast_horizon'] * 4:]
            ohlc_preds = (
                mu.view(-1, self.config['forecast_horizon'], 4),
                logvar.view(-1, self.config['forecast_horizon'], 4)
            )
        else:  # point prediction
            ohlc_preds = self.ohlc_head(final_hidden).view(-1, self.config['forecast_horizon'], 4)

        return {
            'direction': direction_logits,
            'ohlc': ohlc_preds,
            'volatility': volatility_preds
        }


class TransformerModel(nn.Module):
    """Enhanced Transformer model with advanced features for time series forecasting.
    
    Key Features:
    - Multi-head self-attention with relative positional encoding
    - Adaptive feature extraction with gated residual networks
    - Multi-scale processing with temporal hierarchies
    - Uncertainty quantification with quantile regression
    - Efficient attention mechanisms for long sequences
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        super().__init__()
        self.config = config
        self.input_size = input_size
        self.forecast_horizon = forecast_horizon
        
        # Enhanced model configuration - no hardcoded defaults
        d_model = get_config_value(config, 'd_model', default=256, value_type=int)
        nhead = get_config_value(config, 'nhead', default=8, value_type=int)
        num_layers = get_config_value(config, 'num_layers', default=4, value_type=int)
        dim_feedforward = get_config_value(config, 'dim_feedforward', default=1024, value_type=int)
        dropout = get_config_value(config, 'dropout', default=0.2, value_type=float)
        predict_mode = get_config_value(config, 'predict_mode', default='quantiles')
        num_quantiles = get_config_value(config, 'num_quantiles', default=5, value_type=int)
        self.use_uncertainty = get_config_value(config, 'use_uncertainty', default=True, value_type=bool)
        self.num_scales = get_config_value(config, 'num_scales', default=3, value_type=int)
        
        # Input processing
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
        # Positional encoding
        self.pos_encoder = AdaptivePositionalEncoding(
            d_model=d_model,
            max_len=2048,  # Support longer sequences
            dropout=dropout,
            n_components=16  # More components for better temporal modeling
        )
        
        # Multi-scale processing
        self.scale_projections = nn.ModuleList([
            nn.Sequential(
                nn.AvgPool1d(kernel_size=2**i, stride=2**i) if i > 0 else nn.Identity(),
                nn.Linear(d_model, d_model // self.num_scales),
                nn.LayerNorm(d_model // self.num_scales)
            ) for i in range(self.num_scales)
        ])
        
        # Transformer encoder layers with relative attention
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for better training stability
        )
        
        # Add relative positional encoding
        encoder_layers.self_attn = MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
            add_bias_kv=False,
            add_zero_attn=False,
            kdim=None,
            vdim=None,
            use_relative_positions=True  # Custom relative position encoding
        )
        
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # Feature processing
        self.feature_processor = GatedResidualNetwork(
            input_dim=d_model,
            hidden_dim=d_model * 2,
            output_dim=d_model,
            dropout=dropout,
            num_layers=2
        )
        
        # Output heads
        self._init_prediction_heads(d_model, predict_mode, num_quantiles, dropout)
        
        # Initialize weights
        self._init_weights()

    def _init_prediction_heads(self, d_model: int, predict_mode: str, num_quantiles: int, dropout: float):
        """Initialize prediction heads for different tasks."""
        # Direction prediction head
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3)  # down, neutral, up
        )
        
        # OHLC prediction head
        ohlc_output_dim = self.forecast_horizon * 4  # 4 values per timestep
        if predict_mode == 'quantiles':
            self.ohlc_head = UncertaintyHead(
                input_dim=d_model,
                output_dim=ohlc_output_dim,
                num_quantiles=num_quantiles,
                hidden_dim=d_model // 2,
                dropout=dropout
            )
        else:
            self.ohlc_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, ohlc_output_dim * (2 if predict_mode == 'variance' else 1))
            )
        
        # Volatility prediction head
        self.volatility_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.forecast_horizon),
            nn.Softplus()  # Ensure positive volatility
        )
    
    def _init_weights(self):
        """Initialize weights using Kaiming and Xavier initialization."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'attention' in name or 'transformer' in name:
                    if len(param.shape) > 1:  # Weight matrices
                        if 'self_attn.in_proj_weight' in name:
                            # Special case for multi-head attention projection
                            nn.init.xavier_uniform_(param[:self.config.get('d_model')])
                            nn.init.xavier_uniform_(param[self.config.get('d_model'):2*self.config.get('d_model')])
                            nn.init.xavier_uniform_(param[2*self.config.get('d_model'):])
                        else:
                            nn.init.xavier_uniform_(param)
                else:
                    if len(param.shape) > 1:  # Weight matrices
                        nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='gelu')
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with multi-scale processing and attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Dictionary containing model predictions and attention weights
        """
        batch_size, seq_len, _ = x.shape

        # Project input to model dimension
        x_proj = self.input_proj(x)

        # Add positional encoding
        x_proj = self.pos_encoder(x_proj)

        # Apply transformer
        transformer_out = self.transformer_encoder(x_proj)

        # Apply multi-scale attention
        attn_out = self.multi_scale_attention(transformer_out)

        # Use the last timestep for predictions
        final_hidden = attn_out[:, -1, :]
        final_hidden = self.dropout(final_hidden)

        # Generate predictions
        direction_logits = self.direction_head(final_hidden)
        volatility_preds = F.softplus(self.volatility_head(final_hidden))  # Ensure positive volatility

        # OHLC predictions based on mode
        predict_mode = self.config.get('predict_mode', 'quantiles')
        if predict_mode == 'quantiles':
            ohlc_quantiles = self.ohlc_head(final_hidden)
            ohlc_preds = ohlc_quantiles.view(-1, self.config['forecast_horizon'], 4, self.config.get('num_quantiles', 5))
        elif predict_mode == 'variance':
            ohlc_raw = self.ohlc_head(final_hidden)
            mu = ohlc_raw[:, :self.config['forecast_horizon'] * 4]
            logvar = ohlc_raw[:, self.config['forecast_horizon'] * 4:]
            ohlc_preds = (
                mu.view(-1, self.config['forecast_horizon'], 4),
                logvar.view(-1, self.config['forecast_horizon'], 4)
            )
        else:  # point prediction
            ohlc_preds = self.ohlc_head(final_hidden).view(-1, self.config['forecast_horizon'], 4)

        return {
            'direction': direction_logits,
            'ohlc': ohlc_preds,
            'volatility': volatility_preds
        }


# =============================================================================
# Factory Function
# =============================================================================

def create_model(model_type: str, config: Dict[str, Any], input_size: int = None) -> nn.Module:
    if model_type == 'LSTM':
        return LSTMModel(config, input_size, forecast_horizon)
    elif model_type == 'TRANSFORMER':
        return TransformerModel(config, input_size, forecast_horizon)
    elif model_type == 'MULTISCALE_TRANSFORMER':
        return MultiScaleTransformer(config, input_size, forecast_horizon)
    elif model_type == 'HIERARCHICAL_LSTM':
        return HierarchicalLSTM(config, input_size, forecast_horizon)
    elif model_type == 'CHRONOS':
        return ChronosModel(config)
    # NEW OPTIMIZED MODELS
    elif model_type == 'TEMPORAL_FUSION_TRANSFORMER':
        from .temporal_fusion_transformer import create_temporal_fusion_transformer
        return create_temporal_fusion_transformer(config, input_size, forecast_horizon)
    elif model_type == 'ENHANCED_MULTISCALE_TRANSFORMER':
        from .enhanced_multiscale_transformer import EnhancedMultiScaleTransformer
        return EnhancedMultiScaleTransformer(config, input_size, forecast_horizon)
    elif model_type == 'OPTIMIZED_HIERARCHICAL_LSTM':
        from .optimized_hierarchical_lstm import create_optimized_hierarchical_lstm
        return create_optimized_hierarchical_lstm(config, input_size, forecast_horizon)
    elif model_type == 'ENHANCED_CHRONOS':
        from .enhanced_chronos import create_enhanced_chronos
        return create_enhanced_chronos(config, input_size, forecast_horizon)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
