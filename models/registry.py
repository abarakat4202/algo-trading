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
    
    # Enhanced Chronos Model
    try:
        from .enhanced_chronos import EnhancedChronosModel
        ModelFactory.register('enhanced_chronos', EnhancedChronosModel)
        logger.info("Registered EnhancedChronosModel")
    except Exception as e:
        logger.warning(f"Could not register EnhancedChronosModel: {e}")
    
    # Enhanced MultiScale Transformer
    try:
        from .enhanced_multiscale_transformer import EnhancedMultiScaleTransformer
        ModelFactory.register('enhanced_multiscale_transformer', EnhancedMultiScaleTransformer)
        logger.info("Registered EnhancedMultiScaleTransformer")
    except Exception as e:
        logger.warning(f"Could not register EnhancedMultiScaleTransformer: {e}")
    
    # Optimized Hierarchical LSTM
    try:
        from .optimized_hierarchical_lstm import OptimizedHierarchicalLSTM
        ModelFactory.register('optimized_hierarchical_lstm', OptimizedHierarchicalLSTM)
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


def register_enhanced_multiscale_transformer():
    """Register Enhanced MultiScale Transformer model."""
    try:
        from .enhanced_multiscale_transformer import EnhancedMultiScaleTransformer
        
        # TODO: Wrap in IFinancialModel adapter or refactor model to implement interface
        logger.debug("Enhanced MultiScale Transformer available for registration")
    except ImportError as e:
        logger.warning(f"Could not import Enhanced MultiScale Transformer: {e}")


def register_optimized_hierarchical_lstm():
    """Register Optimized Hierarchical LSTM model."""
    try:
        from .optimized_hierarchical_lstm import create_optimized_hierarchical_lstm
        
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
            'enhanced_multiscale_transformer',
            'optimized_hierarchical_lstm'
        ],
        'note': 'Models will be registered as they are refactored to implement IFinancialModel'
    }


# Auto-register on import (optional)
# Uncomment when models implement IFinancialModel
# register_all_models()
