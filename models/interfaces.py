"""
Model interfaces for financial forecasting.

Defines abstract base classes for models, trainers, and ensemble strategies.
Follows Dependency Inversion Principle - depend on abstractions, not concrete implementations.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import torch
import torch.nn as nn


class IFinancialModel(ABC, nn.Module):
    """
    Interface for all financial forecasting models.
    
    All models must implement:
    - forward(): Make predictions
    - compute_loss(): Calculate model-specific loss
    - get_uncertainty(): Provide uncertainty estimates
    """
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor [batch_size, sequence_length, features]
            
        Returns:
            Dictionary with predictions:
                - 'direction': Direction predictions [batch_size, num_classes]
                - 'ohlc': OHLC predictions [batch_size, horizon * 4]
                - 'volatility': Volatility predictions [batch_size, horizon]
        """
        pass
    
    @abstractmethod
    def compute_loss(
        self, 
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute model-specific loss.
        
        Args:
            predictions: Model predictions (from forward())
            targets: Ground truth targets
            **kwargs: Additional loss parameters (e.g., epoch, weights)
            
        Returns:
            Combined loss tensor
        """
        pass
    
    @abstractmethod
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get uncertainty estimates for predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with uncertainty estimates:
                - 'direction_uncertainty': Entropy or confidence scores
                - 'ohlc_uncertainty': Prediction intervals or std
                - 'volatility_uncertainty': Uncertainty estimates
        """
        pass
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information for logging/debugging."""
        return {
            'model_type': self.__class__.__name__,
            'num_parameters': self.get_num_parameters(),
            'device': next(self.parameters()).device,
        }

