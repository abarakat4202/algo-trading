"""
Simple LSTM model as fallback for debugging.
Much simpler than TFT - easier to debug if TFT keeps collapsing.
"""
import torch
import torch.nn as nn
from typing import Dict, Any
from models.base_model import BaseFinancialModel


class SimpleLSTMClassifier(BaseFinancialModel):
    """
    Simple LSTM for direction classification.
    Minimal architecture for debugging collapse issues.
    """
    
    def __init__(self, config: Dict[str, Any], input_size: int, forecast_horizon: int, **kwargs):
        """Initialize simple LSTM classifier."""
        super().__init__(config=config, input_size=input_size, forecast_horizon=forecast_horizon)
        
        # Get model config
        model_config = config.get('models', {}).get('simple_lstm', {})
        self.hidden_size = model_config.get('hidden_size', 128)
        self.num_layers = model_config.get('num_layers', 2)
        self.dropout = model_config.get('dropout', 0.2)
        
        # Simple LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
        )
        
        # Direction head (simple)
        direction_scheme = config['data'].get('direction_classification', 'binary')
        from utils.target_utils import get_num_classes_for_scheme
        num_classes = get_num_classes_for_scheme(direction_scheme)
        
        self.direction_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size // 2, num_classes)
        )
        
        # OHLC head (simple)
        self.ohlc_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size // 2, forecast_horizon * 4)
        )
        
        # Volatility head (simple)
        self.volatility_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size // 2, forecast_horizon),
            nn.Softplus()  # Ensure positive
        )
        
        self.logger.info(f"SimpleLSTM created: {self.get_num_parameters():,} parameters")
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_size)
            
        Returns:
            Dictionary with predictions
        """
        # LSTM encoding
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use last hidden state
        last_hidden = lstm_out[:, -1, :]  # (batch_size, hidden_size)
        
        # Predictions
        batch_size = x.size(0)
        ohlc_raw = self.ohlc_head(last_hidden)  # Shape: (batch, horizon*4)
        
        outputs = {
            'direction': self.direction_head(last_hidden),
            'ohlc': ohlc_raw,  # Keep flat for loss computation: (batch, horizon*4)
            'volatility': self.volatility_head(last_hidden)  # (batch, horizon)
        }
        
        return outputs
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return self.config.get('models', {}).get('simple_lstm', {
            'hidden_size': 128,
            'num_layers': 2,
            'dropout': 0.2,
            'batch_size': 64,
            'learning_rate': 0.0001,
            'weight_decay': 0.0001,
            'epochs': 50
        })
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'name': 'SimpleLSTMClassifier',
            'type': 'LSTM',
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'num_parameters': self.get_num_parameters(),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
    
    def compute_loss(self, predictions: Dict[str, torch.Tensor], 
                     targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute loss (required by BaseFinancialModel).
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Total loss
        """
        # Direction loss with class weights
        direction_loss = nn.functional.cross_entropy(
            predictions['direction'], 
            targets['direction'],
            label_smoothing=0.01
        )
        
        # OHLC loss
        ohlc_loss = nn.functional.mse_loss(
            predictions['ohlc'],
            targets['ohlc']
        )
        
        # Volatility loss
        vol_loss = nn.functional.mse_loss(
            predictions['volatility'],
            targets['volatility']
        )
        
        # Combined loss
        total_loss = direction_loss + 0.5 * ohlc_loss + 0.3 * vol_loss
        return total_loss
    
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get prediction uncertainty (required by BaseFinancialModel).
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with uncertainty estimates
        """
        with torch.no_grad():
            outputs = self.forward(x)
            
            # Direction uncertainty (entropy)
            dir_probs = torch.softmax(outputs['direction'], dim=-1)
            dir_entropy = -(dir_probs * torch.log(dir_probs + 1e-7)).sum(dim=-1)
            
            return {
                'direction_entropy': dir_entropy,
                'direction_confidence': dir_probs.max(dim=-1)[0]
            }
