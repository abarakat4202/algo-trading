"""
Base Financial Model with common functionality.

Provides default implementations for IFinancialModel to reduce boilerplate.
Models can inherit from this and only override what they need.
"""
from abc import abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from core import _app
from utils.target_utils import get_num_classes_for_scheme

from .interfaces import IFinancialModel


class BaseFinancialModel(IFinancialModel):
    """
    Base implementation of IFinancialModel with sensible defaults.
    
    Provides:
    - Config handling
    - Model saving/loading
    - Default uncertainty estimation
    - Device management
    - Common utilities
    
    Models should inherit from this and implement:
    - forward(): Required - model predictions
    - compute_loss(): Required - loss calculation
    - get_uncertainty(): Optional - override for better uncertainty
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, **kwargs):
        """
        Initialize base model.
        
        Args:
            config: Model configuration dictionary
            **kwargs: Additional model-specific parameters
        """
        super().__init__()
        self.config = config or {}
        app = _app()
        self.logger = app.make("logger", name=self.__class__.__name__)

        # Extract common config values
        self.input_size = kwargs.get('input_size', config.get('input_size', 100) if config else 100)
        self.forecast_horizon = kwargs.get('forecast_horizon', config.get('forecast_horizon', 4) if config else 4)
        direction_classification = config.get('data.direction_classification', 'multi_class')
        self.num_classes = kwargs.get('num_classes', get_num_classes_for_scheme(direction_classification)) if config else 4

        model_config = self.get_model_config()

        # Model configuration (config-driven)
        self.hidden_dim = model_config.get('hidden_dim', 320)
        self.num_heads = model_config.get('num_heads', 10)
        self.num_layers = model_config.get('num_layers', 6)
        self.dropout = model_config.get('dropout', 0.15)
        self.num_quantiles = model_config.get('num_quantiles', 5)
        self.quantile_levels = model_config.get('quantile_levels', [0.01, 0.05, 0.1, 0.9, 0.95, 0.99])

        self.hidden_size = model_config.get('hidden_size', 320)
        self.d_model = model_config.get('d_model', 320)
        self.nhead = model_config.get('nhead', 10)
        self.scales = model_config.get('scales', [1, 2, 4, 8, 16])

        self.use_pretrained = model_config.get('use_pretrained', True)
        self.freeze_chronos = model_config.get('freeze_chronos', True)

        self.use_attention = model_config.get('use_attention', True)
        self.use_skip_connections = model_config.get('use_skip_connections', True)
        self.use_uncertainty = model_config.get('use_uncertainty', True)

        self.num_static_vars = model_config.get('num_static_vars', 4)  # Market regimes

        # Training state
        self._is_trained = False
        self._training_metrics = {}
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Must be implemented by subclass."""
        pass
    
    @abstractmethod
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """Must be implemented by subclass."""
        pass
    
    def get_model_config(self) -> Dict[str, Any]:
        match self.__class__.__name__:
            case 'MultiScaleTransformer':
                return self.config.get('models', {}).get('multiscale_transformer', {})
            case 'OptimizedHierarchicalLSTM':
                return self.config.get('models', {}).get('hierarchical_lstm', {})
            case 'Chronos':
                return self.config.get('models', {}).get('chronos', {})
            case 'TemporalFusionTransformer':
                return self.config.get('models', {}).get('temporal_fusion_transformer', {})
            case _:
                return self.config.get('models', {}).get(self.__class__.__name__, {})
        """Get model configuration."""
    
    def get_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Default uncertainty estimation using prediction variance.
        
        Override this for model-specific uncertainty (e.g., dropout-based, ensemble-based).
        """
        # Put model in eval mode for consistency
        was_training = self.training
        self.eval()
        
        with torch.no_grad():
            predictions = self.forward(x)
        
        # Restore training mode
        if was_training:
            self.train()
        
        # Default: Use prediction entropy/variance as uncertainty proxy
        batch_size = x.shape[0]
        
        uncertainty = {
            'direction_uncertainty': torch.zeros(batch_size, device=x.device),
            'ohlc_uncertainty': torch.zeros(batch_size, self.forecast_horizon * 4, device=x.device),
            'volatility_uncertainty': torch.zeros(batch_size, self.forecast_horizon, device=x.device)
        }
        
        # For direction, use entropy as uncertainty
        if 'direction' in predictions:
            probs = torch.softmax(predictions['direction'], dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
            uncertainty['direction_uncertainty'] = entropy
        
        return uncertainty
    
    def predict(self, x: torch.Tensor, return_uncertainty: bool = False) -> Dict[str, Any]:
        """
        High-level prediction method (convenience wrapper).
        
        Args:
            x: Input tensor
            return_uncertainty: Whether to include uncertainty estimates
            
        Returns:
            Dictionary with predictions and optionally uncertainties
        """
        was_training = self.training
        self.eval()
        
        with torch.no_grad():
            predictions = self.forward(x)
            
            result = {
                'predictions': predictions,
                'model_type': self.__class__.__name__
            }
            
            if return_uncertainty:
                result['uncertainty'] = self.get_uncertainty(x)
        
        if was_training:
            self.train()
        
        return result
    
    def save_model(self, path: str, **metadata) -> None:
        """
        Save model checkpoint with metadata.
        
        Args:
            path: Save path
            **metadata: Additional metadata to save
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_type': self.__class__.__name__,
            'config': self.config,
            'model_config': self.get_model_config(),
            'input_size': self.input_size,
            'forecast_horizon': self.forecast_horizon,
            'num_classes': self.num_classes,
            'is_trained': self._is_trained,
            'training_metrics': self._training_metrics,
            **metadata
        }
        
        torch.save(checkpoint, path)
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            path: Checkpoint path
            map_location: Device to load to
            
        Returns:
            Checkpoint metadata
        """
        checkpoint = torch.load(path, map_location=map_location)
        self.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore metadata
        self._is_trained = checkpoint.get('is_trained', False)
        self._training_metrics = checkpoint.get('training_metrics', {})
        
        self.logger.info(f"Model loaded from {path}")
        
        return {
            'model_type': checkpoint.get('model_type'),
            'config': checkpoint.get('config'),
            'training_metrics': self._training_metrics
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Extended model info including config and training state."""
        base_info = super().get_model_info()
        base_info.update({
            'input_size': self.input_size,
            'forecast_horizon': self.forecast_horizon,
            'num_classes': self.num_classes,
            'is_trained': self._is_trained,
            'has_config': self.config is not None
        })
        return base_info
    
    def set_training_metrics(self, metrics: Dict[str, float]) -> None:
        """Store training metrics for later reference."""
        self._training_metrics = metrics
        self._is_trained = True
    
    def get_training_metrics(self) -> Dict[str, float]:
        """Get stored training metrics."""
        return self._training_metrics.copy()
    
    def to_device(self, device: torch.device) -> 'BaseFinancialModel':
        """Move model to device (convenience method)."""
        return self.to(device)
    
    def count_parameters(self, trainable_only: bool = True) -> int:
        """
        Count model parameters.
        
        Args:
            trainable_only: Count only trainable parameters
            
        Returns:
            Parameter count
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    def freeze_layers(self, layer_names: Optional[list] = None) -> None:
        """
        Freeze model layers.
        
        Args:
            layer_names: Specific layers to freeze (None = freeze all)
        """
        if layer_names is None:
            for param in self.parameters():
                param.requires_grad = False
        else:
            for name, param in self.named_parameters():
                if any(layer in name for layer in layer_names):
                    param.requires_grad = False
        
        self.logger.info(f"Froze layers: {layer_names if layer_names else 'all'}")
    
    def unfreeze_layers(self, layer_names: Optional[list] = None) -> None:
        """
        Unfreeze model layers.
        
        Args:
            layer_names: Specific layers to unfreeze (None = unfreeze all)
        """
        if layer_names is None:
            for param in self.parameters():
                param.requires_grad = True
        else:
            for name, param in self.named_parameters():
                if any(layer in name for layer in layer_names):
                    param.requires_grad = True
        
        self.logger.info(f"Unfroze layers: {layer_names if layer_names else 'all'}")
