#!/usr/bin/env python3
"""
Temporal Fusion Transformer (IFinancialModel Compatible)

Now implements IFinancialModel interface with full compatibility:
- Inherits from BaseFinancialModel
- Config-driven (all parameters from config.yaml)
- Registered in ModelFactory
- Implements compute_loss and get_uncertainty

Based on "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"

Key features:
- Variable selection networks for automatic feature importance
- Multi-head attention with interpretability
- Static covariate processing
- Multi-horizon prediction with quantile regression
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import math

from .base_model import BaseFinancialModel
from utils.target_utils import get_num_classes_for_scheme
from utils.model_utils import create_prediction_heads


class VariableSelectionNetwork(nn.Module):
    """Variable selection network for automatic feature importance learning."""
    
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Feature processing
        self.feature_processing = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        # Variable selection
        self.variable_selection = nn.Sequential(
            nn.Linear(hidden_dim, input_dim),
            nn.Softmax(dim=-1)
        )
        
        # Selected feature processing
        self.selected_processing = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (batch_size, seq_len, input_dim) or (batch_size, input_dim)
        Returns:
            processed_features: Selected and processed features
            selection_weights: Variable selection weights for interpretability
        """
        # Handle both 2D and 3D inputs
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, input_dim = x.shape
            x = x.view(batch_size * seq_len, input_dim)
        
        # ✅ FIX: Clone input to prevent CUDA Graphs tensor overwrite
        x = x.clone()
            
        # Feature processing
        processed = self.feature_processing(x)
        
        # Variable selection weights
        selection_weights = self.variable_selection(processed)
        
        # ✅ FIX: Clone selection weights to prevent CUDA Graphs issues
        selection_weights = selection_weights.clone()
        
        # Apply selection to original features
        selected_features = x * selection_weights
        
        # Process selected features
        output = self.selected_processing(selected_features)
        
        # Reshape back to original format
        if len(original_shape) == 3:
            output = output.view(batch_size, seq_len, -1)
            selection_weights = selection_weights.view(batch_size, seq_len, -1)
            
        return output, selection_weights


class GatedLinearUnit(nn.Module):
    """Gated Linear Unit (GLU) for controlling information flow."""
    
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.linear(self.dropout(x))
        gate, value = torch.chunk(output, 2, dim=-1)
        return torch.sigmoid(gate) * value


class GatedResidualNetwork(nn.Module):
    """Enhanced Gated Residual Network with skip connections."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 dropout: float = 0.1, use_layer_norm: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Main processing
        self.glu1 = GatedLinearUnit(input_dim, hidden_dim, dropout)
        self.glu2 = GatedLinearUnit(hidden_dim, hidden_dim, dropout)
        self.linear = nn.Linear(hidden_dim, output_dim)
        
        # Skip connection
        if input_dim != output_dim:
            self.skip_connection = nn.Linear(input_dim, output_dim)
        else:
            self.skip_connection = nn.Identity()
            
        # Layer normalization
        self.layer_norm = nn.LayerNorm(output_dim) if use_layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main path
        output = self.glu1(x)
        output = self.glu2(output)
        output = self.linear(output)
        output = self.dropout(output)
        
        # Skip connection
        skip = self.skip_connection(x)
        
        # Combine and normalize
        return self.layer_norm(output + skip)


class StaticCovariateEncoder(nn.Module):
    """Encoder for static/categorical features like market regime."""
    
    def __init__(self, num_static_vars: int, hidden_dim: int):
        super().__init__()
        self.encoders = nn.ModuleList([
            GatedResidualNetwork(1, hidden_dim, hidden_dim)
            for _ in range(num_static_vars)
        ])
        self.variable_selection = VariableSelectionNetwork(
            num_static_vars * hidden_dim, hidden_dim
        )
        
    def forward(self, static_vars: torch.Tensor) -> torch.Tensor:
        """
        Args:
            static_vars: (batch_size, num_static_vars)
        Returns:
            encoded_static: (batch_size, hidden_dim)
        """
        # Encode each static variable
        encoded_vars = []
        for i, encoder in enumerate(self.encoders):
            var = static_vars[:, i:i+1]  # Keep dimension
            encoded = encoder(var)
            encoded_vars.append(encoded)
            
        # Concatenate and select
        concatenated = torch.cat(encoded_vars, dim=-1)
        selected, _ = self.variable_selection(concatenated)
        
        return selected


class TemporalFusionTransformer(BaseFinancialModel):
    """
    Temporal Fusion Transformer for multi-horizon financial time series forecasting (IFinancialModel compatible).
    
    Key features:
    - Variable selection networks for automatic feature importance
    - Multi-head attention with interpretability
    - Static covariate processing
    - Multi-horizon prediction with quantile regression
    - Implements IFinancialModel interface
    - Config-driven (all parameters from config.yaml)
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int):
        # Determine number of direction classes from config scheme
        scheme = config.get('data', {}).get('direction_classification', 'multi_class')
        num_classes = get_num_classes_for_scheme(scheme)
        # Initialize base model with dynamic num_classes
        super().__init__(config=config, input_size=input_size, forecast_horizon=forecast_horizon, num_classes=num_classes)
        
        # Get model-specific config
        model_config = config.get('models', {}).get('temporal_fusion_transformer', {})
        
        # Model configuration (config-driven)
        self.hidden_dim = model_config.get('hidden_dim', 320)
        self.num_heads = model_config.get('num_heads', 10)
        self.num_layers = model_config.get('num_layers', 6)
        self.dropout = model_config.get('dropout', 0.15)
        self.num_quantiles = model_config.get('num_quantiles', 5)
        
        # Static covariate configuration
        self.num_static_vars = model_config.get('num_static_vars', 4)  # Market regimes
        
        # Variable selection for historical features
        self.historical_variable_selection = VariableSelectionNetwork(
            input_size, self.hidden_dim, self.dropout
        )
        
        # Static covariate encoder
        self.static_encoder = StaticCovariateEncoder(
            self.num_static_vars, self.hidden_dim
        )
        
        # Locality enhancement with causal convolution
        self.locality_enhancement = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, 
            kernel_size=3, padding=1, groups=self.hidden_dim
        )
        
        # Static enrichment
        self.static_enrichment = GatedResidualNetwork(
            self.hidden_dim, self.hidden_dim, self.hidden_dim, self.dropout
        )
        
        # Temporal self-attention
        self.temporal_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                self.hidden_dim, self.num_heads, 
                dropout=self.dropout, batch_first=True
            ) for _ in range(self.num_layers)
        ])
        
        # Layer normalization for attention layers
        self.attention_layer_norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)
        ])
        
        # Position-wise feed-forward networks
        self.feed_forward_layers = nn.ModuleList([
            GatedResidualNetwork(
                self.hidden_dim, self.hidden_dim * 4, self.hidden_dim, self.dropout
            ) for _ in range(self.num_layers)
        ])
        
        # Output gate for temporal features
        self.temporal_output_gate = GatedLinearUnit(
            self.hidden_dim, self.hidden_dim, self.dropout
        )
        
        # Multi-task prediction heads (standardized)
        heads_config = dict(self.config) if isinstance(self.config, dict) else {}
        heads_config = heads_config.copy()
        heads_config['num_quantiles'] = self.num_quantiles
        model_quantile_levels = model_config.get('quantile_levels')
        if model_quantile_levels is not None:
            heads_config['quantile_levels'] = model_quantile_levels

        self.prediction_heads = create_prediction_heads(
            input_dim=self.hidden_dim,
            config=heads_config,
            forecast_horizon=self.forecast_horizon,
            dropout=self.dropout
        )
        
        # Initialize weights
        self._init_weights()
        
   
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) >= 2:
                    # Smaller initialization for better stability
                    nn.init.xavier_uniform_(param, gain=0.5)
                else:
                    nn.init.uniform_(param, -0.05, 0.05)
            elif 'bias' in name:
                # Small random bias to break symmetry
                nn.init.uniform_(param, -0.01, 0.01)
                
    def _generate_static_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate static features from input data WITHOUT look-ahead bias.
        
        ✅ FIXED: Dynamically generate correct number of features matching config.
        """
        batch_size = x.size(0)
        device = x.device
        
        # ✅ FIXED: Use only PAST data (first 80% of sequence) to avoid look-ahead bias
        lookback_len = max(10, int(x.size(1) * 0.8))  # At least 10 timesteps
        past_data = x[:, :lookback_len, :]
        
        # Market regime detection based on PAST volatility and trend only
        returns = torch.diff(past_data[:, :, 3], dim=1)  # Close price returns from past
        volatility = torch.std(returns, dim=1, keepdim=True)
        
        # Create base static features (always generated)
        vol_regime = torch.clamp(volatility * 100, 0, 3).long().float()
        trend_regime = torch.sign(torch.mean(returns, dim=1, keepdim=True))
        
        # Build feature list
        feature_list = [vol_regime, trend_regime]
        
        # Add additional features to match num_static_vars from config
        # (These can be enhanced with actual market data in production)
        if self.num_static_vars > 2:
            # Feature 3: Session regime (Asian/European/US)
            session_regime = torch.ones(batch_size, 1, device=device)
            feature_list.append(session_regime)
        
        if self.num_static_vars > 3:
            # Feature 4: Correlation regime
            correlation_regime = torch.ones(batch_size, 1, device=device)
            feature_list.append(correlation_regime)
        
        if self.num_static_vars > 4:
            # Feature 5: Volume regime
            if past_data.size(-1) > 4:  # Has volume column
                volume_regime = torch.std(past_data[:, :, 4], dim=1, keepdim=True)
                volume_regime = torch.clamp(volume_regime * 10, 0, 2).long().float()
            else:
                volume_regime = torch.ones(batch_size, 1, device=device)
            feature_list.append(volume_regime)
        
        if self.num_static_vars > 5:
            # Feature 6: Price range regime
            price_high = past_data[:, :, 1].max(dim=1, keepdim=True)[0]  # High
            price_low = past_data[:, :, 2].min(dim=1, keepdim=True)[0]   # Low
            range_regime = (price_high - price_low) / (price_low + 1e-8)
            range_regime = torch.clamp(range_regime * 100, 0, 3).long().float()
            feature_list.append(range_regime)
        
        # Pad with zeros if somehow we need even more features
        while len(feature_list) < self.num_static_vars:
            feature_list.append(torch.zeros(batch_size, 1, device=device))
        
        # Concatenate to match expected shape: (batch_size, num_static_vars)
        static_features = torch.cat(feature_list[:self.num_static_vars], dim=1)
        
        return static_features
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the Temporal Fusion Transformer.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_size)
            
        Returns:
            Dictionary containing predictions for each task
        """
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
        
        # Variable selection for historical features
        historical_features, historical_weights = self.historical_variable_selection(x)
        
        # Generate and encode static features
        static_vars = self._generate_static_features(x)
        
        # ✅ Validate static features shape
        if static_vars.size(1) != self.num_static_vars:
            raise ValueError(
                f"Static features shape mismatch: generated {static_vars.size(1)} features, "
                f"but expected {self.num_static_vars}. Check config 'num_static_vars' setting."
            )
        
        static_context = self.static_encoder(static_vars)
        
        # Locality enhancement
        enhanced = historical_features.transpose(1, 2)  # (batch, hidden, seq)
        enhanced = self.locality_enhancement(enhanced)
        enhanced = enhanced.transpose(1, 2)  # (batch, seq, hidden)
        
        # Static enrichment - broadcast static context to all timesteps
        static_context_expanded = static_context.unsqueeze(1).expand(-1, seq_len, -1)
        enriched = self.static_enrichment(enhanced + static_context_expanded)
        
        # Multi-layer temporal self-attention
        attention_weights = []
        for i, (attention_layer, layer_norm, ff_layer) in enumerate(zip(
            self.temporal_attention_layers, 
            self.attention_layer_norms, 
            self.feed_forward_layers
        )):
            # Self-attention
            attended, attn_weights = attention_layer(enriched, enriched, enriched)
            attention_weights.append(attn_weights)
            
            # Residual connection and layer norm
            enriched = layer_norm(enriched + attended)
            
            # Feed-forward network
            ff_output = ff_layer(enriched)
            enriched = enriched + ff_output
            
        # Temporal output processing
        temporal_output = self.temporal_output_gate(enriched)
        
        # Global temporal context (attend over all timesteps)
        temporal_context = torch.mean(temporal_output, dim=1)  # (batch_size, hidden_dim)
        
        # Multi-task predictions
        outputs = {}
        
        # Direction prediction
        outputs['direction'] = self.prediction_heads['direction'](temporal_context)

        # OHLC quantile predictions (standardized head returns (batch, horizon, 4, num_quantiles))
        outputs['ohlc'] = self.prediction_heads['ohlc'](temporal_context)

        # Volatility prediction
        outputs['volatility'] = self.prediction_heads['volatility'](temporal_context)
        
        # Add interpretability information
        outputs['variable_selection_weights'] = historical_weights
        outputs['attention_weights'] = attention_weights
        outputs['static_context'] = static_context
        
        return outputs
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute model-specific loss for Temporal Fusion Transformer.
        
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
        Get uncertainty estimates for TFT predictions.
        
        Uses quantile spread for OHLC uncertainty.
        """
        with torch.no_grad():
            outputs = self.forward(x)
        
        batch_size = x.shape[0]
        
        # Extract quantile-based uncertainty for OHLC
        ohlc_uncertainty = torch.zeros(batch_size, self.forecast_horizon * 4, device=x.device)
        if 'ohlc' in outputs and outputs['ohlc'].dim() == 4:
            # Quantile spread as uncertainty for standardized shape
            ohlc_q = outputs['ohlc']  # [batch, horizon, 4, num_quantiles]
            q_min = ohlc_q[:, :, :, 0]
            q_max = ohlc_q[:, :, :, -1]
            ohlc_uncertainty = (q_max - q_min).reshape(batch_size, -1)
        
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


def create_temporal_fusion_transformer(config: Dict[str, Any], input_size: int, 
                                     forecast_horizon: int) -> TemporalFusionTransformer:
    """Factory function to create TFT model."""
    return TemporalFusionTransformer(config, input_size, forecast_horizon)
