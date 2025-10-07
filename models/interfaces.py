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


class IEnsembleStrategy(ABC):
    """
    Interface for ensemble prediction strategies.
    
    Defines how to combine predictions from multiple models.
    """
    
    @abstractmethod
    def combine_predictions(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Combine predictions from multiple models.
        
        Args:
            predictions: List of prediction dictionaries from different models
            weights: Optional weights for each model
            
        Returns:
            Combined prediction dictionary
        """
        pass
    
    @abstractmethod
    def combine_uncertainties(
        self,
        uncertainties: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Combine uncertainty estimates from multiple models.
        
        Args:
            uncertainties: List of uncertainty dictionaries
            
        Returns:
            Combined uncertainty dictionary
        """
        pass


class IModelTrainer(ABC):
    """
    Interface for model training strategies.
    
    Separates training logic from model definition.
    """
    
    @abstractmethod
    def train_epoch(
        self,
        model: IFinancialModel,
        data_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        **kwargs
    ) -> Dict[str, float]:
        """
        Train model for one epoch.
        
        Args:
            model: Model to train
            data_loader: Training data loader
            optimizer: Optimizer
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary with training metrics (loss, accuracy, etc.)
        """
        pass
    
    @abstractmethod
    def validate_epoch(
        self,
        model: IFinancialModel,
        data_loader: torch.utils.data.DataLoader,
        **kwargs
    ) -> Dict[str, float]:
        """
        Validate model for one epoch.
        
        Args:
            model: Model to validate
            data_loader: Validation data loader
            **kwargs: Additional validation parameters
            
        Returns:
            Dictionary with validation metrics
        """
        pass
    
    def save_checkpoint(
        self,
        model: IFinancialModel,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        path: str
    ) -> None:
        """
        Save model checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            metrics: Current metrics
            path: Save path
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'model_info': model.get_model_info()
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(
        self,
        model: IFinancialModel,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            model: Model to load weights into
            path: Checkpoint path
            optimizer: Optional optimizer to load state into
            
        Returns:
            Checkpoint metadata (epoch, metrics, etc.)
        """
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'model_info': checkpoint.get('model_info', {})
        }


class ILossFunction(ABC):
    """
    Interface for loss functions.
    
    Allows for custom, composable loss functions.
    """
    
    @abstractmethod
    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute loss.
        
        Args:
            predictions: Model predictions
            targets: Ground truth
            **kwargs: Additional parameters
            
        Returns:
            Loss tensor
        """
        pass
    
    def get_name(self) -> str:
        """Get loss function name."""
        return self.__class__.__name__
