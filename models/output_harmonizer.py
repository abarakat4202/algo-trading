#!/usr/bin/env python3
"""
Output Shape Harmonizer for Mixed-Model Ensembles

Provides utilities to harmonize prediction outputs from different models
with varying output shapes, enabling seamless mixed-model ensembling.

✅ UPDATED: All models now output standard format after fixes:
- Temporal Fusion Transformer: [batch, horizon, 4, quantiles]
- Enhanced Multiscale Transformer: [batch, horizon, 4, quantiles]
- Optimized Hierarchical LSTM: [batch, horizon, 4, quantiles]
- Enhanced Chronos: [batch, horizon, 4, quantiles]

Standard format:
- direction: [batch, num_classes]
- ohlc: [batch, horizon, 4, quantiles]  ← ALL MODELS USE THIS NOW
- volatility: [batch, horizon]

This module handles legacy formats and verifies shape consistency.
"""
import torch
from typing import Dict, List, Tuple
import logging


class OutputHarmonizer:
    """
    Harmonizes prediction outputs from different models to enable ensemble operations.
    
    Standard output format:
    - direction: [batch, num_classes]
    - ohlc: [batch, horizon, 4, quantiles]  # STANDARD FORMAT
    - volatility: [batch, horizon]
    """
    
    def __init__(self, forecast_horizon: int = 4, num_quantiles: int = 5):
        """
        Initialize output harmonizer.
        
        Args:
            forecast_horizon: Number of time steps to forecast
            num_quantiles: Number of quantile predictions
        """
        self.forecast_horizon = forecast_horizon
        self.num_quantiles = num_quantiles
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def harmonize_predictions(self, predictions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Harmonize a single model's predictions to standard format.
        
        Args:
            predictions: Raw predictions from a model
            
        Returns:
            Harmonized predictions in standard format
        """
        harmonized = {}
        
        # Direction predictions (already consistent)
        if 'direction' in predictions:
            harmonized['direction'] = predictions['direction']
        
        # OHLC predictions (needs harmonization)
        if 'ohlc' in predictions:
            harmonized['ohlc'] = self._harmonize_ohlc(predictions['ohlc'])
        
        # Volatility predictions (already consistent)
        if 'volatility' in predictions:
            harmonized['volatility'] = predictions['volatility']
        
        # Copy over any additional outputs (for interpretability)
        for key in predictions:
            if key not in harmonized:
                harmonized[key] = predictions[key]
        
        return harmonized
    
    def _harmonize_ohlc(self, ohlc: torch.Tensor) -> torch.Tensor:
        """
        Convert OHLC predictions to standard shape: [batch, horizon, 4, quantiles]
        
        ✅ After fixes, all models use Case 1 (standard format):
        - [batch, horizon, 4, quantiles] -> already standard (ALL MODELS)
        
        Legacy support for old formats:
        - [batch, quantiles, horizon*4] -> reshape (no longer used)
        - [batch, horizon, 4] -> add quantile dimension
        - [batch, horizon*4] -> reshape and add quantile dimension
        """
        batch_size = ohlc.shape[0]
        
        # Case 1: ✅ Already in standard format [batch, horizon, 4, quantiles]
        # ALL models now hit this case after fixes
        if ohlc.dim() == 4 and ohlc.shape[1] == self.forecast_horizon and ohlc.shape[2] == 4:
            return ohlc
        
        # Case 2: [batch, quantiles, horizon*4] -> [batch, horizon, 4, quantiles]
        if ohlc.dim() == 3 and ohlc.shape[1] == self.num_quantiles:
            # ohlc shape: [batch, quantiles, horizon*4]
            # Reshape to: [batch, quantiles, horizon, 4]
            ohlc_reshaped = ohlc.view(batch_size, self.num_quantiles, self.forecast_horizon, 4)
            # Permute to: [batch, horizon, 4, quantiles]
            return ohlc_reshaped.permute(0, 2, 3, 1)
        
        # Case 3: [batch, horizon, 4] (no quantiles) -> add quantile dimension
        if ohlc.dim() == 3 and ohlc.shape[1] == self.forecast_horizon and ohlc.shape[2] == 4:
            # Replicate for all quantiles (single point estimate)
            return ohlc.unsqueeze(-1).expand(-1, -1, -1, self.num_quantiles)
        
        # Case 4: [batch, horizon*4] -> reshape and add quantile dimension
        if ohlc.dim() == 2:
            # Reshape to [batch, horizon, 4]
            ohlc_reshaped = ohlc.view(batch_size, self.forecast_horizon, 4)
            # Add quantile dimension
            return ohlc_reshaped.unsqueeze(-1).expand(-1, -1, -1, self.num_quantiles)
        
        # Fallback: return as-is with warning
        self.logger.warning(f"Unexpected OHLC shape: {ohlc.shape}, returning as-is")
        return ohlc
    
    def harmonize_batch_predictions(
        self, 
        predictions_list: List[Dict[str, torch.Tensor]]
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Harmonize predictions from multiple models.
        
        Args:
            predictions_list: List of prediction dicts from different models
            
        Returns:
            List of harmonized prediction dicts
        """
        return [self.harmonize_predictions(preds) for preds in predictions_list]
    
    def verify_harmonization(
        self,
        predictions_list: List[Dict[str, torch.Tensor]]
    ) -> Tuple[bool, str]:
        """
        Verify that all predictions are harmonized and compatible for ensembling.
        
        Args:
            predictions_list: List of harmonized prediction dicts
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not predictions_list:
            return False, "Empty predictions list"
        
        # Get reference shapes from first model
        ref = predictions_list[0]
        
        for i, preds in enumerate(predictions_list[1:], 1):
            # Check direction shape
            if 'direction' in ref and 'direction' in preds:
                if ref['direction'].shape != preds['direction'].shape:
                    return False, f"Direction shape mismatch at model {i}: {ref['direction'].shape} vs {preds['direction'].shape}"
            
            # Check OHLC shape (should all be [batch, horizon, 4, quantiles])
            if 'ohlc' in ref and 'ohlc' in preds:
                if ref['ohlc'].shape != preds['ohlc'].shape:
                    return False, f"OHLC shape mismatch at model {i}: {ref['ohlc'].shape} vs {preds['ohlc'].shape}"
            
            # Check volatility shape
            if 'volatility' in ref and 'volatility' in preds:
                if ref['volatility'].shape != preds['volatility'].shape:
                    return False, f"Volatility shape mismatch at model {i}: {ref['volatility'].shape} vs {preds['volatility'].shape}"
        
        return True, "All predictions harmonized successfully"


def create_output_harmonizer(forecast_horizon: int = 4, num_quantiles: int = 5) -> OutputHarmonizer:
    """Factory function to create OutputHarmonizer."""
    return OutputHarmonizer(forecast_horizon, num_quantiles)
