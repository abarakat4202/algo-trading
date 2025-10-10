"""
Model Registry - Registers all available models with the ModelFactory.

This module should be imported after model definitions to register them.
Provides centralized model registration and discovery.
"""
import logging

from .factory import ModelFactory

logger = logging.getLogger(__name__)


def register_all_models() -> None:
    """
    Register all available financial forecasting models.
    
    This function should be called once at startup to register all models.
    Models can then be created via ModelFactory.create().
    """
    # Register models that implement IFinancialModel
    
    # Simple LSTM (fallback model for debugging)
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from simple_lstm_model import SimpleLSTMClassifier
        ModelFactory.register('simple_lstm', SimpleLSTMClassifier)
        logger.info("✅ Registered SimpleLSTMClassifier")
    except Exception as e:
        logger.warning(f"Could not register Simple LSTM: {e}")
    
    # Enhanced Chronos Model
    try:
        from .chronos import Chronos
        ModelFactory.register('chronos', Chronos)
        logger.info("Registered Chronos")
    except Exception as e:
        logger.warning(f"Could not register Chronos: {e}")
    
    # Enhanced MultiScale Transformer
    try:
        from .multiscale_transformer import MultiScaleTransformer
        ModelFactory.register('multiscale_transformer', MultiScaleTransformer)
        logger.info("Registered MultiScaleTransformer")
    except Exception as e:
        logger.warning(f"Could not register MultiScaleTransformer: {e}")
    
    # Optimized Hierarchical LSTM
    try:
        from .hierarchical_lstm import OptimizedHierarchicalLSTM
        ModelFactory.register('hierarchical_lstm', OptimizedHierarchicalLSTM)
        logger.info("Registered OptimizedHierarchicalLSTM")
    except Exception as e:
        logger.warning(f"Could not register OptimizedHierarchicalLSTM: {e}")
    
    # Temporal Fusion Transformer
    try:
        from .temporal_fusion_transformer import TemporalFusionTransformer
        ModelFactory.register('temporal_fusion_transformer', TemporalFusionTransformer)
        logger.info("Registered TemporalFusionTransformer")
    except Exception as e:
        logger.warning(f"Could not register TemporalFusionTransformer: {e}")
    
    logger.info("Model registration complete")
    logger.info(f"Registered models: {ModelFactory.list_models()}")


def register_temporal_fusion_transformer():
    """Register Temporal Fusion Transformer model."""
    try:
        from .temporal_fusion_transformer import create_temporal_fusion_transformer
        
        # TODO: Wrap in IFinancialModel adapter or refactor model to implement interface
        # For now, this is a placeholder
        logger.debug("Temporal Fusion Transformer available for registration")
    except ImportError as e:
        logger.warning(f"Could not import Temporal Fusion Transformer: {e}")


def register_multiscale_transformer():
    """Register Enhanced MultiScale Transformer model."""
    try:
        from .multiscale_transformer import MultiScaleTransformer
        
        # TODO: Wrap in IFinancialModel adapter or refactor model to implement interface
        logger.debug("Enhanced MultiScale Transformer available for registration")
    except ImportError as e:
        logger.warning(f"Could not import Enhanced MultiScale Transformer: {e}")


def register_hierarchical_lstm():
    """Register Optimized Hierarchical LSTM model."""
    try:
        from .hierarchical_lstm import create_hierarchical_lstm
        
        # TODO: Wrap in IFinancialModel adapter or refactor model to implement interface
        logger.debug("Optimized Hierarchical LSTM available for registration")
    except ImportError as e:
        logger.warning(f"Could not import Optimized Hierarchical LSTM: {e}")


def get_available_models() -> dict:
    """
    Get information about all available models.
    
    Returns:
        Dictionary with model information
    """
    return {
        'registered': ModelFactory.list_models(),
        'available_for_registration': [
            'temporal_fusion_transformer',
            'multiscale_transformer',
            'hierarchical_lstm'
        ],
        'note': 'Models will be registered as they are refactored to implement IFinancialModel'
    }


# Auto-register on import (optional)
# Uncomment when models implement IFinancialModel
# register_all_models()
