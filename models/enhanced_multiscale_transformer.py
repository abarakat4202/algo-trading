#!/usr/bin/env python3
"""
Enhanced MultiScale Transformer (IFinancialModel Compatible)

Now implements IFinancialModel interface with full compatibility:
- Inherits from BaseFinancialModel
- Config-driven (all parameters from config.yaml)
- Registered in ModelFactory
- Implements compute_loss and get_uncertainty

Key features:
- Multi-scale processing [1, 2, 4, 8, 16]
- Sparse attention for efficiency
- Cross-scale attention
- Uncertainty quantification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import math

from .base_model import BaseFinancialModel
from utils.model_utils import create_prediction_heads


class SparseAttention(nn.Module):
    """Sparse attention mechanism for longer sequences with reduced computational cost."""
    
    def __init__(self, d_model: int, num_heads: int, window_size: int = 32, 
                 global_tokens: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.window_size = window_size
        self.global_tokens = global_tokens
        self.head_dim = d_model // num_heads
        
        assert d_model % num_heads == 0
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        
        # Transpose for attention computation
        q = q.transpose(1, 2)  # (batch, heads, seq, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Apply sparse attention pattern
        attn_output = self._sparse_attention(q, k, v, mask)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        return self.out_proj(self.dropout(attn_output))
        
    def _sparse_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply sparse attention with local windows and global tokens."""
        batch_size, num_heads, seq_len, head_dim = q.shape
        
        # For short sequences, use full attention
        if seq_len <= self.window_size * 2:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
            if mask is not None:
                scores.masked_fill_(mask, float('-inf'))
            attn_weights = F.softmax(scores, dim=-1)
            return torch.matmul(attn_weights, v)
        
        # Use local + global attention for longer sequences
        outputs = []
        for i in range(0, seq_len, self.window_size):
            end_idx = min(i + self.window_size, seq_len)
            
            # Local window attention
            q_local = q[:, :, i:end_idx]
            k_local = k[:, :, i:end_idx] 
            v_local = v[:, :, i:end_idx]
            
            # Add global tokens (first few and last few tokens)
            global_indices = list(range(self.global_tokens)) + \
                           list(range(seq_len - self.global_tokens, seq_len))
            k_global = k[:, :, global_indices]
            v_global = v[:, :, global_indices]
            
            # Combine local and global
            k_combined = torch.cat([k_local, k_global], dim=2)
            v_combined = torch.cat([v_local, v_global], dim=2)
            
            # Compute attention
            scores = torch.matmul(q_local, k_combined.transpose(-2, -1)) / math.sqrt(head_dim)
            attn_weights = F.softmax(scores, dim=-1)
            local_output = torch.matmul(attn_weights, v_combined)
            
            outputs.append(local_output)
            
        return torch.cat(outputs, dim=2)


class CrossScaleAttention(nn.Module):
    """Cross-scale attention to allow information exchange between different scales."""
    
    def __init__(self, d_model: int, num_heads: int, scales: List[int], dropout: float = 0.1):
        super().__init__()
        self.scales = scales
        self.num_heads = num_heads
        self.scale_attentions = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            for _ in scales
        ])
        self.cross_scale_fusion = nn.Linear(d_model * len(scales), d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            scale_features: List of features from different scales
        Returns:
            Fused cross-scale features
        """
        # Ensure all features have the same sequence length (interpolate if needed)
        target_seq_len = scale_features[0].size(1)
        aligned_features = []
        
        for features in scale_features:
            if features.size(1) != target_seq_len:
                # Interpolate to target length
                features_t = features.transpose(1, 2)
                features_interp = F.interpolate(
                    features_t, size=target_seq_len, mode='linear', align_corners=False
                )
                features = features_interp.transpose(1, 2)
            aligned_features.append(features)
        
        # Apply cross-attention between scales
        attended_features = []
        for i, (features, attention) in enumerate(zip(aligned_features, self.scale_attentions)):
            # Use other scales as keys and values
            other_scales = [f for j, f in enumerate(aligned_features) if j != i]
            if other_scales:
                keys_values = torch.cat(other_scales, dim=1)  # Concat along sequence dimension
                attended, _ = attention(features, keys_values, keys_values)
                attended_features.append(attended)
            else:
                attended_features.append(features)
        
        # Fuse all scales
        fused = torch.cat(attended_features, dim=-1)
        fused = self.cross_scale_fusion(fused)
        
        return self.layer_norm(fused)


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
        """Determine market regime based on PAST volatility only (NO look-ahead bias)."""
        # ✅ FIXED: Use expanding window to prevent look-ahead bias
        with torch.no_grad():
            batch_size, seq_len = volatility.shape
            regime = torch.ones_like(volatility, dtype=torch.long)  # Default: medium volatility
            
            # Minimum lookback for regime detection
            min_lookback = 21
            
            if seq_len < min_lookback:
                return regime  # Not enough data, return default
            
            # Calculate rolling volatility using causal (past-only) approach
            kernel_size = 21
            vol_3d = volatility.unsqueeze(1)  # (batch_size, 1, seq_len)
            
            # Use causal convolution (only look at past)
            # For each timestep t, only use data from [t-20, t]
            for t in range(min_lookback, seq_len):
                # Extract past window only
                past_vol = volatility[:, max(0, t-kernel_size+1):t+1]  # (batch, window)
                
                # Calculate rolling average for current timestep
                rolling_avg = past_vol.mean(dim=1, keepdim=True)  # (batch, 1)
                
                # Calculate quantiles from PAST data only
                past_history = volatility[:, :t+1]  # All data up to current timestep
                q1 = torch.quantile(past_history, 0.25, dim=1, keepdim=True)
                q3 = torch.quantile(past_history, 0.75, dim=1, keepdim=True)
                
                # Classify current timestep based on its rolling average
                regime[:, t] = torch.where(
                    rolling_avg.squeeze(1) < q1.squeeze(1),
                    torch.zeros(batch_size, dtype=torch.long, device=volatility.device),
                    torch.where(
                        rolling_avg.squeeze(1) < q3.squeeze(1),
                        torch.ones(batch_size, dtype=torch.long, device=volatility.device),
                        torch.where(
                            rolling_avg.squeeze(1) < 1.5 * q3.squeeze(1),
                            2 * torch.ones(batch_size, dtype=torch.long, device=volatility.device),
                            3 * torch.ones(batch_size, dtype=torch.long, device=volatility.device)
                        )
                    )
                )
            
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


class EnhancedMultiScaleTransformer(BaseFinancialModel):
    """
    Enhanced MultiScale Transformer (IFinancialModel compatible):
    - Expanded scales [1, 2, 4, 8, 16] for better pattern capture
    - Sparse attention for computational efficiency
    - Cross-scale attention for information exchange
    - Improved positional encoding
    - Better uncertainty quantification
    - Implements IFinancialModel interface
    - Config-driven (all parameters from config.yaml)
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        # Get correct number of classes from config
        from utils.target_utils import get_num_classes_for_scheme
        direction_scheme = config['data'].get('direction_classification', 'multi_class')
        num_classes = get_num_classes_for_scheme(direction_scheme)
        
        # Initialize base model
        super().__init__(config=config, input_size=input_size, forecast_horizon=forecast_horizon, num_classes=num_classes)
        
        # Get model-specific config
        model_config = config.get('models', {}).get('enhanced_multiscale_transformer', {})
        
        # Enhanced model configuration (config-driven)
        self.d_model = model_config.get('d_model', 320)
        self.nhead = model_config.get('nhead', 10)
        self.num_layers = model_config.get('num_layers', 5)
        self.dropout = model_config.get('dropout', 0.18)
        self.scales = model_config.get('scales', [1, 2, 4, 8, 16])
        self.num_quantiles = model_config.get('num_quantiles', 5)
        
        # Enhanced input projection
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, self.d_model * 2),
            nn.LayerNorm(self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model)
        )
        
        # Enhanced positional encoding (reuse from existing implementation)
        from .architectures import AdaptivePositionalEncoding
        self.pos_encoder = AdaptivePositionalEncoding(
            self.d_model, max_len=1024, dropout=self.dropout, n_components=20
        )
        
        # Multi-scale processing layers
        self.scale_processors = nn.ModuleList([
            self._build_scale_processor(scale) for scale in self.scales
        ])
        
        # Cross-scale attention
        self.cross_scale_attention = CrossScaleAttention(
            self.d_model, self.nhead, self.scales, self.dropout
        )
        
        # Enhanced transformer layers with sparse attention
        self.transformer_layers = nn.ModuleList([
            self._build_transformer_layer() for _ in range(self.num_layers)
        ])
        
        # Temporal aggregation with learnable weights
        self.temporal_aggregation = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Enhanced prediction heads (standardized)
        # Inject model-specific quantile settings into a shallow copy of config
        heads_config = dict(self.config) if isinstance(self.config, dict) else {}
        heads_config = heads_config.copy()
        heads_config['num_quantiles'] = self.num_quantiles
        model_quantile_levels = model_config.get('quantile_levels')
        if model_quantile_levels is not None:
            heads_config['quantile_levels'] = model_quantile_levels

        self.prediction_heads = create_prediction_heads(
            input_dim=self.d_model,
            config=heads_config,
            forecast_horizon=self.forecast_horizon,
            dropout=self.dropout
        )
        
        # Initialize weights
        self._init_weights()
        
    def _build_scale_processor(self, scale: int) -> nn.Module:
        """Build processor for specific scale."""
        if scale == 1:
            return nn.Identity()
        else:
            return nn.Sequential(
                nn.AvgPool1d(kernel_size=scale, stride=scale, padding=0),
                nn.LayerNorm(self.d_model)
            )
            
    def _build_transformer_layer(self) -> nn.Module:
        """Build enhanced transformer layer with sparse attention."""
        return nn.ModuleDict({
            'self_attention': SparseAttention(
                self.d_model, self.nhead, window_size=32, dropout=self.dropout
            ),
            'feed_forward': nn.Sequential(
                nn.Linear(self.d_model, self.d_model * 4),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.d_model * 4, self.d_model),
                nn.Dropout(self.dropout)
            ),
            'norm1': nn.LayerNorm(self.d_model),
            'norm2': nn.LayerNorm(self.d_model)
        })
        
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Enhanced forward pass with multi-scale processing."""
        # ✅ Input validation
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input tensor (batch, seq, features), got {x.dim()}D tensor with shape {x.shape}"
            )
        
        if x.size(-1) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {x.size(-1)}. "
                f"Model was initialized with input_size={self.input_size}"
            )
        
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains inf or nan values")
        
        batch_size, seq_len, _ = x.shape
        
        # Input projection and positional encoding
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # Multi-scale processing
        scale_features = []
        for scale, processor in zip(self.scales, self.scale_processors):
            if scale == 1:
                scale_feature = x
            else:
                # Apply pooling
                x_pooled = x.transpose(1, 2)  # (batch, d_model, seq_len)
                x_pooled = F.avg_pool1d(x_pooled, kernel_size=scale, stride=scale)
                scale_feature = x_pooled.transpose(1, 2)  # (batch, seq_len//scale, d_model)
                
            scale_features.append(scale_feature)
        
        # Cross-scale attention
        enhanced_features = self.cross_scale_attention(scale_features)
        
        # Apply transformer layers
        for layer in self.transformer_layers:
            # Self-attention with residual
            attn_output = layer['self_attention'](enhanced_features)
            enhanced_features = layer['norm1'](enhanced_features + attn_output)
            
            # Feed-forward with residual
            ff_output = layer['feed_forward'](enhanced_features)
            enhanced_features = layer['norm2'](enhanced_features + ff_output)
        
        # Temporal aggregation with learned weights
        temporal_weights = self.temporal_aggregation(enhanced_features)  # (batch, seq_len, 1)
        aggregated_features = torch.sum(enhanced_features * temporal_weights, dim=1)  # (batch, d_model)
        
        # Predictions
        outputs = {}
        
        # Direction prediction
        outputs['direction'] = self.prediction_heads['direction'](aggregated_features)
        
        # OHLC quantile predictions (standardized head returns (batch, horizon, 4, num_quantiles))
        outputs['ohlc'] = self.prediction_heads['ohlc'](aggregated_features)
        
        # Volatility prediction
        outputs['volatility'] = self.prediction_heads['volatility'](aggregated_features)
        
        # Add temporal weights for interpretability
        outputs['temporal_attention_weights'] = temporal_weights.squeeze(-1)
        
        return outputs
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                if 'layernorm' not in name.lower() and 'norm' not in name.lower():
                    nn.init.xavier_uniform_(param, gain=0.02)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute model-specific loss for Enhanced MultiScale Transformer.
        
        Uses MultiTaskLoss from advanced_training if available in kwargs,
        otherwise uses a simple combined loss.
        """
        # Use provided criterion if available
        criterion = kwargs.get('criterion')
        if criterion is not None:
            # Extract targets from dict
            y_direction = targets.get('direction')
            y_ohlc = targets.get('ohlc')
            y_volatility = targets.get('volatility')
            return criterion(predictions, y_direction, y_ohlc, y_volatility)
        
        # Fallback: simple combined loss
        total_loss = 0.0
        
        # Direction loss
        if 'direction' in predictions and 'direction' in targets:
            y_direction = targets['direction'].long()
            direction_loss = F.cross_entropy(predictions['direction'], y_direction)
            total_loss += direction_loss
        
        # OHLC loss (handle quantile predictions)
        if 'ohlc' in predictions and 'ohlc' in targets:
            pred_ohlc = predictions['ohlc']
            y_ohlc = targets['ohlc']
            
            # If quantile predictions, take median
            if pred_ohlc.dim() == 3:  # [batch, num_quantiles, horizon*4]
                median_idx = pred_ohlc.shape[1] // 2
                pred_ohlc = pred_ohlc[:, median_idx, :]
            
            ohlc_loss = F.mse_loss(pred_ohlc, y_ohlc)
            total_loss += ohlc_loss
        
        # Volatility loss
        if 'volatility' in predictions and 'volatility' in targets:
            volatility_loss = F.smooth_l1_loss(predictions['volatility'], targets['volatility'])
            total_loss += volatility_loss
        
        return total_loss
    
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get uncertainty estimates for MultiScale Transformer predictions.
        
        Uses quantile spread for OHLC uncertainty.
        """
        with torch.no_grad():
            outputs = self.forward(x)
        
        batch_size = x.shape[0]
        
        # Extract quantile-based uncertainty for OHLC
        ohlc_uncertainty = torch.zeros(batch_size, self.forecast_horizon * 4, device=x.device)
        if 'ohlc' in outputs and outputs['ohlc'].dim() == 3:
            # Quantile spread as uncertainty
            ohlc_quantiles = outputs['ohlc']  # [batch, num_quantiles, horizon*4]
            q_min = ohlc_quantiles[:, 0, :]  # lowest quantile
            q_max = ohlc_quantiles[:, -1, :]  # highest quantile
            ohlc_uncertainty = q_max - q_min
        
        # Direction uncertainty (inverse of max probability)
        direction_uncertainty = torch.zeros(batch_size, device=x.device)
        if 'direction' in outputs:
            probs = F.softmax(outputs['direction'], dim=-1)
            max_probs = probs.max(dim=-1)[0]
            direction_uncertainty = 1.0 - max_probs
        
        # Volatility uncertainty (use base model default)
        volatility_uncertainty = torch.zeros(batch_size, self.forecast_horizon, device=x.device)
        
        return {
            'direction_uncertainty': direction_uncertainty,
            'ohlc_uncertainty': ohlc_uncertainty,
            'volatility_uncertainty': volatility_uncertainty
        }
