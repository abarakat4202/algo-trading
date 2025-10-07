"""
Optimized Hierarchical LSTM (IFinancialModel Compatible)

Now implements IFinancialModel interface with full compatibility:
- Inherits from BaseFinancialModel
- Config-driven (all parameters from config.yaml)
- Registered in ModelFactory
- Implements compute_loss and get_uncertainty

Key Enhancements:
- Multi-scale processing with expanded scales
- Advanced attention mechanisms (multi-head + self-attention)
- Residual connections and layer normalization
- Improved feature fusion with gated networks
- Advanced temporal processing
- Uncertainty quantification
- Better initialization and regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple
import math
import numpy as np

from .base_model import BaseFinancialModel


class PositionalEncoding(nn.Module):
    """Enhanced positional encoding with learnable components."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Standard sinusoidal encoding
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
        # Learnable positional embedding
        self.learnable_pe = nn.Parameter(torch.randn(max_len, d_model) * 0.1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        # Combine fixed and learnable positional encodings
        pos_encoding = self.pe[:seq_len, :].transpose(0, 1) + self.learnable_pe[:seq_len].unsqueeze(0)
        x = x + pos_encoding
        return self.dropout(x)


class GatedResidualNetwork(nn.Module):
    """Advanced gated residual network for feature processing."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 dropout: float = 0.1, use_layer_norm: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_layer_norm = use_layer_norm
        
        # Main processing layers
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Sigmoid()
        )
        
        # Skip connection projection
        if input_dim != output_dim:
            self.skip_projection = nn.Linear(input_dim, output_dim)
        else:
            self.skip_projection = None
            
        # Layer normalization
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main processing path
        out = F.relu(self.linear1(x))
        out = self.dropout(out)
        out = self.linear2(out)
        
        # Gated connection
        gate = self.gate(x)
        out = gate * out
        
        # Skip connection
        skip = self.skip_projection(x) if self.skip_projection else x
        out = out + skip
        
        # Layer normalization
        if self.use_layer_norm:
            out = self.layer_norm(out)
            
        return out


class MultiScaleLSTMEncoder(nn.Module):
    """Enhanced multi-scale LSTM encoder with attention."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 scale: int, dropout: float = 0.1, use_attention: bool = True):
        super().__init__()
        self.scale = scale
        self.use_attention = use_attention
        
        # Scale processing - using adaptive pooling in forward() to avoid dynamic stride issues
        
        # Layer normalization
        self.input_norm = nn.LayerNorm(input_size)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Self-attention mechanism
        if use_attention:
            self.self_attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=max(1, hidden_size // 64),
                dropout=dropout,
                batch_first=True
            )
            self.attention_norm = nn.LayerNorm(hidden_size)
        
        # Feature processing
        self.feature_processor = GatedResidualNetwork(
            input_dim=hidden_size,
            hidden_dim=hidden_size * 2,
            output_dim=hidden_size,
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, features = x.shape
        
        # Apply scaling if needed - use compilation-friendly approach
        if self.scale > 1 and seq_len >= self.scale:
            # Use fixed stride approach for compilation compatibility
            # Calculate the largest valid length that's divisible by scale
            valid_len = (seq_len // self.scale) * self.scale
            if valid_len > 0:
                # Truncate to valid length first
                x_truncated = x[:, :valid_len, :]
                # Reshape for pooling: (batch, features, seq_len)
                x_pooled = x_truncated.transpose(1, 2)
                # Use unfold and mean for fixed stride pooling (compilation-friendly)
                x_pooled = x_pooled.unfold(2, self.scale, self.scale).mean(dim=-1)
                # Back to (batch, seq_len, features)
                x = x_pooled.transpose(1, 2)
        
        # Normalize input
        x = self.input_norm(x)
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Self-attention
        if self.use_attention:
            attended, attention_weights = self.self_attention(lstm_out, lstm_out, lstm_out)
            lstm_out = self.attention_norm(lstm_out + attended)
        else:
            attention_weights = None
        
        # Feature processing
        processed = self.feature_processor(lstm_out)
        
        return processed, attention_weights


class OptimizedHierarchicalLSTM(BaseFinancialModel):
    """
    Significantly Enhanced Hierarchical LSTM Model (IFinancialModel compatible)
    
    Key Improvements:
    1. Enhanced multi-scale processing with more scales
    2. Advanced attention mechanisms (multi-head + cross-scale)
    3. Better feature fusion with gated networks
    4. Improved temporal processing
    5. Uncertainty quantification
    6. Better regularization and initialization
    7. Residual connections throughout
    8. Implements IFinancialModel interface
    9. Config-driven (all parameters from config.yaml)
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        # Get correct number of classes from config
        from utils.target_utils import get_num_classes_for_scheme
        direction_scheme = config['data'].get('direction_classification', 'multi_class')
        num_classes = get_num_classes_for_scheme(direction_scheme)
        
        # Initialize base model
        super().__init__(config=config, input_size=input_size, forecast_horizon=forecast_horizon, num_classes=num_classes)
        
        # Get model-specific config
        model_config = config.get('models', {}).get('optimized_hierarchical_lstm', {})
        
        # Enhanced model configuration (config-driven)
        self.hidden_size = model_config.get('hidden_size', 320)
        self.num_layers = model_config.get('num_layers', 4)
        self.dropout = model_config.get('dropout', 0.25)
        self.scales = model_config.get('scales', [1, 3, 6, 12])
        self.use_attention = model_config.get('use_attention', True)
        self.use_skip_connections = model_config.get('use_skip_connections', True)
        self.use_uncertainty = model_config.get('use_uncertainty', True)
        self.num_quantiles = model_config.get('num_quantiles', 5)
        
        # Input processing
        self.input_projection = nn.Linear(input_size, self.hidden_size)
        self.input_norm = nn.LayerNorm(self.hidden_size)
        self.pos_encoder = PositionalEncoding(self.hidden_size, dropout=self.dropout)
        
        # Multi-scale encoders - use consistent hidden_size for each scale
        # Each encoder outputs hidden_size features, concatenation will create hidden_size * num_scales
        self.scale_encoders = nn.ModuleList([
            MultiScaleLSTMEncoder(
                input_size=self.hidden_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                scale=scale,
                dropout=self.dropout,
                use_attention=self.use_attention
            ) for scale in self.scales
        ])
        
        # Dimension reduction projection after concatenation
        multi_scale_dim = self.hidden_size * len(self.scales)
        self.multi_scale_projection = nn.Linear(multi_scale_dim, self.hidden_size)
        
        # Cross-scale attention
        self.cross_scale_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=8,
            dropout=self.dropout,
            batch_first=True
        )
        self.cross_attention_norm = nn.LayerNorm(self.hidden_size)
        
        # Skip connection projection (if needed)
        if self.use_skip_connections:
            self.skip_projection = nn.Linear(input_size, self.hidden_size)
        
        # Feature fusion network
        fusion_input_dim = self.hidden_size * 2 if self.use_skip_connections else self.hidden_size
        self.feature_fusion = GatedResidualNetwork(
            input_dim=fusion_input_dim,
            hidden_dim=self.hidden_size * 2,
            output_dim=self.hidden_size,
            dropout=self.dropout
        )
        
        # Enhanced temporal processing
        self.temporal_processor = nn.ModuleList([
            nn.LSTM(
                input_size=self.hidden_size,
                hidden_size=self.hidden_size,
                num_layers=2,
                batch_first=True,
                dropout=self.dropout,
                bidirectional=False
            ),
            nn.LayerNorm(self.hidden_size),
            GatedResidualNetwork(
                input_dim=self.hidden_size,
                hidden_dim=self.hidden_size * 2,
                output_dim=self.hidden_size,
                dropout=self.dropout
            )
        ])
        
        # Global attention pooling
        self.global_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=8,
            dropout=self.dropout,
            batch_first=True
        )
        self.global_query = nn.Parameter(torch.randn(1, 1, self.hidden_size))
        
        # Prediction heads using standardized implementation
        from utils.model_utils import create_prediction_heads
        self.prediction_heads = create_prediction_heads(
            input_dim=self.hidden_size,
            config=config,
            model_config=self.get_model_config(),
            forecast_horizon=forecast_horizon,
            dropout=self.dropout
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_prediction_heads(self):
        """DEPRECATED: Now using standardized prediction heads."""
        # This method is kept for backward compatibility but no longer used
        pass
        
        # Uncertainty estimation head
        if self.use_uncertainty:
            self.uncertainty_head = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size // 4),
                nn.LayerNorm(self.hidden_size // 4),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size // 4, 1),
                nn.Sigmoid()
            )
    
    def _init_weights(self):
        """Enhanced weight initialization."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if 'head' in name:
                    # Smaller initialization for output layers
                    nn.init.xavier_uniform_(module.weight, gain=0.5)
                else:
                    nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for param in module.parameters():
                    if len(param.shape) >= 2:
                        nn.init.orthogonal_(param.data)
                    else:
                        nn.init.zeros_(param.data)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ✅ Enhanced input validation
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input tensor (batch, seq, features), got {x.dim()}D tensor with shape {x.shape}"
            )
        
        batch_size, seq_len, input_features = x.shape
        
        if input_features != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {input_features}. "
                f"Model was initialized with input_size={self.input_size}"
            )
        
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains inf or nan values")
        
        # Input processing
        original_x = x
        x = self.input_projection(x)
        x = self.input_norm(x)
        x = self.pos_encoder(x)
        
        # Multi-scale processing
        scale_outputs = []
        attention_weights = []
        
        for encoder in self.scale_encoders:
            scale_out, attn_weights = encoder(x)
            scale_outputs.append(scale_out)
            if attn_weights is not None:
                attention_weights.append(attn_weights)
        
        # Ensure all scale outputs have the same sequence length
        # Use adaptive pooling to standardize sequence lengths
        target_seq_len = scale_outputs[0].size(1)  # Use the first scale as reference
        
        standardized_outputs = []
        for scale_out in scale_outputs:
            if scale_out.size(1) != target_seq_len:
                # Use adaptive pooling to match sequence length
                scale_out = F.adaptive_avg_pool1d(
                    scale_out.transpose(1, 2), target_seq_len
                ).transpose(1, 2)
            standardized_outputs.append(scale_out)
        
        # Concatenate scale outputs and project to consistent dimension
        multi_scale_concat = torch.cat(standardized_outputs, dim=-1)
        multi_scale_features = self.multi_scale_projection(multi_scale_concat)
        
        # Cross-scale attention
        cross_attended, cross_attn_weights = self.cross_scale_attention(
            multi_scale_features, multi_scale_features, multi_scale_features
        )
        multi_scale_features = self.cross_attention_norm(multi_scale_features + cross_attended)
        
        # Feature fusion with skip connections
        if self.use_skip_connections:
            # Create skip connection from input
            skip_connection = F.adaptive_avg_pool1d(
                original_x.transpose(1, 2), multi_scale_features.size(1)
            ).transpose(1, 2)
            
            # ✅ Validate skip connection dimensions
            if skip_connection.size(-1) != self.input_size:
                # Dimension mismatch - adjust via adaptive pooling
                skip_connection = F.adaptive_avg_pool1d(
                    skip_connection.transpose(1, 2), self.input_size
                ).transpose(1, 2)
            
            skip_projected = self.skip_projection(skip_connection)
            fusion_input = torch.cat([multi_scale_features, skip_projected], dim=-1)
        else:
            fusion_input = multi_scale_features
        
        fused_features = self.feature_fusion(fusion_input)
        
        # Enhanced temporal processing
        temporal_out, _ = self.temporal_processor[0](fused_features)
        temporal_out = self.temporal_processor[1](temporal_out)
        temporal_out = self.temporal_processor[2](temporal_out)
        
        # Global attention pooling
        batch_size = temporal_out.size(0)
        global_query = self.global_query.expand(batch_size, -1, -1)
        global_features, global_attn_weights = self.global_attention(
            global_query, temporal_out, temporal_out
        )
        global_features = global_features.squeeze(1)  # Remove sequence dimension
        
        # Generate predictions using standardized heads
        outputs = {}
        
        # Direction prediction
        outputs['direction'] = self.prediction_heads['direction'](global_features)
        
        # OHLC prediction (standardized head handles quantiles)
        outputs['ohlc'] = self.prediction_heads['ohlc'](global_features)
        
        # Volatility prediction
        outputs['volatility'] = self.prediction_heads['volatility'](global_features)
        
        # Attention weights for interpretability
        outputs['attention_weights'] = {
            'cross_scale': cross_attn_weights,
            'global': global_attn_weights
        }
        
        return outputs
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute model-specific loss for Hierarchical LSTM.
        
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
        
        # OHLC loss (handle quantile predictions and uncertainty)
        if 'ohlc' in predictions and 'ohlc' in targets:
            pred_ohlc = predictions['ohlc']
            y_ohlc = targets['ohlc']
            
            # Handle different output formats
            if pred_ohlc.dim() == 4:  # [batch, horizon, 4, num_quantiles]
                median_idx = pred_ohlc.shape[-1] // 2
                pred_ohlc = pred_ohlc[:, :, :, median_idx].reshape(pred_ohlc.size(0), -1)
            elif pred_ohlc.dim() == 3:  # [batch, horizon, 4]
                pred_ohlc = pred_ohlc.reshape(pred_ohlc.size(0), -1)
            
            ohlc_loss = F.mse_loss(pred_ohlc, y_ohlc)
            total_loss += ohlc_loss
        
        # Volatility loss
        if 'volatility' in predictions and 'volatility' in targets:
            volatility_loss = F.smooth_l1_loss(predictions['volatility'], targets['volatility'])
            total_loss += volatility_loss
        
        return total_loss
    
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get uncertainty estimates for Hierarchical LSTM predictions.
        
        Uses quantile spread for OHLC uncertainty and explicit uncertainty head if available.
        """
        with torch.no_grad():
            outputs = self.forward(x)
        
        batch_size = x.shape[0]
        
        # Extract quantile-based uncertainty for OHLC
        ohlc_uncertainty = torch.zeros(batch_size, self.forecast_horizon * 4, device=x.device)
        if 'ohlc' in outputs and outputs['ohlc'].dim() == 4:
            # Quantile spread as uncertainty
            ohlc_quantiles = outputs['ohlc']  # [batch, horizon, 4, num_quantiles]
            q_min = ohlc_quantiles[:, :, :, 0]  # lowest quantile
            q_max = ohlc_quantiles[:, :, :, -1]  # highest quantile
            ohlc_uncertainty = (q_max - q_min).reshape(batch_size, -1)
        
        # Direction uncertainty (inverse of max probability)
        direction_uncertainty = torch.zeros(batch_size, device=x.device)
        if 'direction' in outputs:
            probs = F.softmax(outputs['direction'], dim=-1)
            max_probs = probs.max(dim=-1)[0]
            direction_uncertainty = 1.0 - max_probs
        
        # Volatility uncertainty
        volatility_uncertainty = torch.zeros(batch_size, self.forecast_horizon, device=x.device)
        if 'uncertainty' in outputs:
            # Use explicit uncertainty head if available
            volatility_uncertainty = outputs['uncertainty']
        
        return {
            'direction_uncertainty': direction_uncertainty,
            'ohlc_uncertainty': ohlc_uncertainty,
            'volatility_uncertainty': volatility_uncertainty
        }


def create_optimized_hierarchical_lstm(config: Dict[str, Any], input_size: int, 
                                     forecast_horizon: int) -> OptimizedHierarchicalLSTM:
    """Factory function to create optimized hierarchical LSTM."""
    return OptimizedHierarchicalLSTM(config, input_size, forecast_horizon)
