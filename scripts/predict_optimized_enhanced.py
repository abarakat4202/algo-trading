#!/usr/bin/env python3
"""
Enhanced Optimized Prediction Script for XAU/USD Trading System
Clear, interpretable outputs with comprehensive trading signals and risk management.
Config-driven by config_optimized.yaml with highly dynamic workflow.
"""
import argparse
import sys
import os
from pathlib import Path
import traceback

from sklearn.base import check_is_fitted


# Add project root to Python path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core import app
from data.orchestrator import DataPipelineOrchestrator
from data.interfaces import IDataPipelineOrchestrator
from data.features import FeatureEngineer
import warnings
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import joblib

from utils.logging import PerformanceTracker

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import torch

# Import optimized components using the workflow files
try:
    from config import load_config
except ImportError:
    # Fallback config loader
    def load_config(config_path=None):
        import yaml
        if config_path is None:
            config_path = 'config_optimized.yaml'
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
            
from models.ensemble_predictor import Predictor
from models.factory import ModelFactory
from models.registry import register_all_models
from models.output_harmonizer import OutputHarmonizer
from analysis.evaluation import ComprehensiveEvaluator
from analysis.visualization_new import ProfessionalTradingVisualizer as TradingVisualizer
# ModelAnalyzer not needed for this script
from trading.signals import SignalGenerator
from utils.logging import setup_logging


class InterpretablePredictor:
    """Enhanced predictor with clear, interpretable outputs for trading decisions."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)
        self.logger.info("🚀 Interpretable Predictor Initializing 🚀")
        
        # Initialize core components with DI
        
        self.orchestrator: DataPipelineOrchestrator = app.make(IDataPipelineOrchestrator)
        self.feature_engineer = FeatureEngineer(config)
        self.advanced_predictor = Predictor(config)
        self.signal_generator = SignalGenerator(config)
        
        # Initialize consistent preprocessing
        from utils.preprocessing_utils import ConsistentPreprocessor, ThresholdCalibrator
        self.preprocessor = ConsistentPreprocessor(config)
        self.threshold_calibrator = ThresholdCalibrator(config)
        
        # Initialize evaluation and analysis components
        self.normalizer = self.orchestrator.normalizer
        self.feature_engineer = self.orchestrator.feature_engineer
        self.advanced_predictor = Predictor(config)
        self.signal_generator = SignalGenerator(config)
        
        # Initialize consistent preprocessing
        from utils.preprocessing_utils import ConsistentPreprocessor, ThresholdCalibrator
        self.preprocessor = ConsistentPreprocessor(config)
        self.threshold_calibrator = ThresholdCalibrator(config)
        
        # Initialize evaluation and analysis components
        if config.get('evaluation', {}).get('enable_comprehensive_evaluation', True):
            self.evaluator = ComprehensiveEvaluator(config)
            self.analyzer = ComprehensiveEvaluator(config)
            
        # Initialize visualization if configured
        if config.get('evaluation', {}).get('enable_visualization', True):
            self.visualizer = TradingVisualizer(config)
        else:
            self.visualizer = None
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        
        # Model management
        self.loaded_models = {}
        self.ensemble_ready = False
        
        # ✅ NEW: Calculate candles per hour based on configurable timeframe
        self.candles_per_hour = self._get_candles_per_hour()
        
        self.logger.info("✅ Interpretable Predictor Initialized Successfully")
    
    def _get_candles_per_hour(self) -> int:
        """Calculate number of candles in 1 hour based on configured timeframe."""
        timeframe = self.config['features'].get('base_timeframe', '15min')
        
        minutes = self._parse_timeframe_to_minutes(timeframe)
        if minutes is None:
            self.logger.warning(f"Unknown timeframe '{timeframe}', defaulting to 15min")
            minutes = 15
        
        return max(1, 60 // minutes)  # Candles in 1 hour
    
    def _parse_timeframe_to_minutes(self, timeframe: str) -> int:
        """Parse timeframe string to minutes."""
        timeframe_map = {
            '1min': 1, '5min': 5, '15min': 15, '30min': 30,
            '1H': 60, '1h': 60, '4H': 240, '4h': 240,
            '1D': 1440
        }
        return timeframe_map.get(timeframe, 15)
    
    def _detect_input_size_from_checkpoint(self, state_dict: Dict) -> Optional[int]:
        """
        Detect input size from checkpoint with multiple fallback strategies.
        
        Returns:
            Detected input size, or None if detection fails
        """
        # Strategy 1: Look for common input projection layers
        input_layer_names = [
            'input_projection.weight',
            'input_layer.weight',
            'input_embed.weight',
            'feature_encoder.0.weight',
            'input_norm.weight'
        ]
        
        for key, tensor in state_dict.items():
            if any(name in key for name in input_layer_names):
                if len(tensor.shape) >= 2:
                    return tensor.shape[1]
        
        # Strategy 2: Look for first linear layer
        for key, tensor in state_dict.items():
            if 'linear' in key.lower() and 'weight' in key and '0.weight' in key:
                if len(tensor.shape) == 2:
                    return tensor.shape[1]
        
        # Strategy 3: Look for LSTM input weights
        for key, tensor in state_dict.items():
            if 'lstm' in key.lower() and 'weight_ih' in key:
                # LSTM weight_ih has shape (4*hidden, input)
                return tensor.shape[1]
        
        # Strategy 4: Look for embedding layers
        for key, tensor in state_dict.items():
            if 'embedding' in key.lower() and 'weight' in key:
                if len(tensor.shape) >= 2:
                    return tensor.shape[1]
        
        return None
    
    def setup_ensemble_models(self, models_dir_path: str) -> None:
        """Setup ensemble with multiple models - Config-aware."""
        ensemble_config = self.config.get('ensemble', {})
        ensemble_method = ensemble_config.get('method', 'bayesian')

        # Import Path here to avoid issues if not already imported
        models_dir = Path(models_dir_path)
        model_files = list(models_dir.glob('*.pth'))
        if not model_files:
            raise ValueError(f"No model files found in {models_dir}")
        
        self.logger.info(f"Setting up {ensemble_method} ensemble with {len(model_files)} models")
        
        models = []
        validation_losses = []
        
        for i, model_path in enumerate(model_files):
            try:
                model = self._load_model_from_path(str(model_path))
                models.append(model)
                
                checkpoint = torch.load(model_path, map_location=self.advanced_predictor.device)
                val_loss = checkpoint.get('best_val_loss', 1.0)
                validation_losses.append(val_loss)
                
                self.loaded_models[f'model_{i}'] = {
                    'path': model_path,
                    'model': model,
                    'val_loss': val_loss
                }
                
            except Exception as e:
                self.logger.error(traceback.format_exc())
                self.logger.error(f"Failed to load model {model_path}: {e}")
                continue
        
        if not models:
            raise ValueError("No models could be loaded successfully")
        
        # Setup ensemble method with output harmonization support
        self.advanced_predictor.setup_ensemble(
            ensemble_method, 
            models,
            validation_losses=validation_losses
        )
        
        # Initialize output harmonizer for mixed-model ensembles
        forecast_horizon = self.config['data'].get('forecast_horizon', 4)
        num_quantiles = self.config['models'].get('temporal_fusion_transformer', {}).get('num_quantiles', 5)
        self.output_harmonizer = OutputHarmonizer(forecast_horizon, num_quantiles)
        
        self.ensemble_ready = True
        self.logger.info(f"✅ Ensemble setup complete with {len(models)} models")
        self.logger.info(f"✅ Output harmonization enabled for mixed-model ensembles")

        # Try to load preprocessing artifacts (scaler, selected features) from the same directory
        try:
            model_dir = Path(models_dir_path)
            scaler_path = model_dir / 'preprocessing_scaler.pkl'
            features_path = model_dir / 'selected_features.json'

            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
                # Attach to both outer pipeline and predictor's pipeline used in preprocessing
                if hasattr(self.orchestrator, 'scaler'):
                    self.orchestrator.scaler = scaler
                if hasattr(self.advanced_predictor, 'data_pipeline') and hasattr(self.advanced_predictor.data_pipeline, 'scaler'):
                    self.advanced_predictor.data_pipeline.scaler = scaler
                self.logger.info(f"🔄 Loaded fitted scaler from {scaler_path}")
            
            if features_path.exists():
                with open(features_path, 'r') as f:
                    data = json.load(f)
                    selected_features = data.get('selected_features', [])
                    
                    # Attach to both pipelines
                    if hasattr(self.orchestrator, 'selected_features'):
                        self.orchestrator.selected_features = selected_features
                    if hasattr(self.advanced_predictor, 'data_pipeline') and hasattr(self.advanced_predictor.data_pipeline, 'selected_features'):
                        self.advanced_predictor.data_pipeline.selected_features = selected_features
                self.logger.info(f"🔄 Loaded selected features ({len(selected_features)}) from {features_path}")
        except Exception as e:
            self.logger.error(traceback.format_exc())
            self.logger.warning(f"⚠️ Failed to load preprocessing artifacts: {e}")

    def _load_model_from_path(self, model_path: str) -> torch.nn.Module:
        """Load model based on path and configuration using ModelFactory."""
        path = Path(model_path)
        name = path.stem.lower()
        
        # Register all models in factory
        register_all_models()
        
        # Determine model type from filename
        if 'tft' in name or 'temporal_fusion' in name:
            model_type = 'temporal_fusion_transformer'
        elif 'emt' in name or 'multiscale' in name:
            model_type = 'enhanced_multiscale_transformer'
        elif 'hlstm' in name or 'hierarchical_lstm' in name:
            model_type = 'optimized_hierarchical_lstm'
        elif 'chronos' in name:
            model_type = 'enhanced_chronos'
        else:
            # Default to TFT
            model_type = 'temporal_fusion_transformer'
            self.logger.warning(f"Could not determine model type from '{name}', defaulting to {model_type}")
        
        # Get input size and forecast horizon
        input_size = self.config['features'].get('k_best_features', 100)
        forecast_horizon = self.config['data']['forecast_horizon']
        
        # Load checkpoint first to get the correct input size
        checkpoint = torch.load(model_path, map_location=self.advanced_predictor.device)
        
        # Extract state dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            state_dict = {}
        
        # ✅ Robust input size detection with multiple fallback strategies
        detected_input_size = self._detect_input_size_from_checkpoint(state_dict)
        if detected_input_size:
            self.logger.info(f"✅ Detected input size from checkpoint: {detected_input_size}")
            input_size = detected_input_size
        else:
            self.logger.warning(f"⚠️ Could not detect input size from checkpoint, using config: {input_size}")
        
        # Create model via ModelFactory
        self.logger.info(f"Creating {model_type} via ModelFactory (input_size={input_size}, forecast_horizon={forecast_horizon})")
        model = ModelFactory.create(
            model_type=model_type,
            config=self.config,
            input_size=input_size,
            forecast_horizon=forecast_horizon
        )
        
        # Load state dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.advanced_predictor.device)
        model.eval()
        
        self.logger.info(f"✅ Loaded {model_type} from {path.name} ({model.get_num_parameters():,} params)")
        
        return model
    
    def predict_with_interpretation(self, data_path: str, save_results: bool = True, start_index: Optional[int] = None) -> Dict[str, Any]:
        """
        Generate interpretable predictions with clear trading signals.
        """
        self.performance_tracker.start_timer()
        
        try:
            self.logger.info(f"🔮 Processing interpretable prediction for {data_path}")
            
            # Load and preprocess data with consistent preprocessing
            df = self.orchestrator.load_and_preprocess_data(data_path)
            df_enhanced = self.orchestrator.engineer_features(df)
            
            # Determine prediction point based on start_index
            if start_index is not None and 0 <= start_index < len(df_enhanced):
                # Use start_index as the prediction point (treating it as the "current" point)
                prediction_point = start_index
                self.logger.info(f"🎯 Forecasting from index {start_index} (point: {df_enhanced.index[start_index]})")
                
                # Truncate data up to the prediction point for training sequences
                df_for_training = df_enhanced.iloc[:start_index+1]
            else:
                # Use the entire dataset (default behavior)
                prediction_point = len(df_enhanced) - 1
                df_for_training = df_enhanced
                self.logger.info(f"🎯 Forecasting from end of dataset (index {prediction_point})")
            
            # Use consistent preprocessing
            X = self.preprocessor.preprocess_for_prediction(df_for_training, self.orchestrator)

            if not self.ensemble_ready:
                raise ValueError("Ensemble not setup. Call setup_ensemble_models() first.")
            
            # Convert to PyTorch tensor if needed
            if isinstance(X, np.ndarray):
                X = torch.FloatTensor(X).to(self.advanced_predictor.device)
            elif not isinstance(X, torch.Tensor):
                X = torch.FloatTensor(X).to(self.advanced_predictor.device)
            else:
                X = X.to(self.advanced_predictor.device)
            
            # Get market context at the prediction point (use df_for_training which has the right length)
            current_price = float(df_for_training['close'].iloc[-1])  # Last available point
            current_atr = float(df_for_training.get('atr_14', df_for_training.get('atr', pd.Series([0.01]))).iloc[-1])
            current_timestamp = df_for_training.index[-1] if hasattr(df_for_training.index, 'to_pydatetime') else pd.Timestamp.now()
            
            # Ensure models are in evaluation mode
            from utils.preprocessing_utils import ensure_model_eval_mode, apply_prediction_postprocessing
            
            for model_info in self.loaded_models.values():
                if 'model' in model_info:
                    ensure_model_eval_mode(model_info['model'])
            
            # Generate ensemble predictions
            with torch.no_grad():
                raw_predictions = self.advanced_predictor.predict(X, apply_filters=True)
            
            # Apply post-processing for consistent outputs
            raw_predictions['predictions'] = apply_prediction_postprocessing(
                raw_predictions.get('predictions', raw_predictions), 
                self.config
            )
            
            # Convert to interpretable format
            # Extract the actual predictions from the nested structure
            actual_predictions = raw_predictions.get('predictions', raw_predictions)
            
            # Create prediction context for timestamp generation
            prediction_context = {
                'prediction_point': prediction_point,
                'prediction_timestamp': current_timestamp,
                'prediction_price': current_price
            }

            interpretable_predictions = self._convert_to_interpretable(actual_predictions, df_enhanced, prediction_context)
            
            # Generate comprehensive trading signals
            trading_signals = self._generate_comprehensive_signals(
                interpretable_predictions, current_price, current_atr, current_timestamp, df_enhanced
            )
            
            # Apply risk management
            risk_managed_signals = self._apply_risk_management(
                trading_signals, current_price, interpretable_predictions
            )
            
            # Compile comprehensive results
            results = {
                'market_context': {
                    'current_price': current_price,
                    'current_atr': current_atr,
                    'timestamp': current_timestamp.isoformat(),
                    'price_change_1h': self._calculate_price_change(df_for_training, self.candles_per_hour),  # ✅ FIXED
                    'volatility_1h': self._calculate_volatility(df_for_training, self.candles_per_hour),
                    'trend_strength': self._calculate_trend_strength(df_for_training)
                },
                'predictions': interpretable_predictions,
                'prediction_context': {
                    'prediction_point': prediction_point,
                    'prediction_timestamp': current_timestamp,
                    'prediction_price': current_price,
                    'start_index_provided': start_index is not None
                },
                'trading_signals': trading_signals,
                'risk_managed_signals': risk_managed_signals,
                'confidence_analysis': self._analyze_confidence(interpretable_predictions),
                'market_regime': self._detect_market_regime(df_enhanced),
                'metadata': {
                    'data_path': data_path,
                    'ensemble_method': self.config['ensemble']['method'],
                    'num_models': len(self.loaded_models),
                    'device': str(self.advanced_predictor.device),
                    'prediction_timestamp': datetime.now().isoformat()
                }
            }
            
            # Performance tracking
            self.performance_tracker.end_timer('prediction')
            self.performance_tracker.record_prediction(success=True)
            results['performance'] = self.performance_tracker.get_performance_summary()
            
            # Save results if requested
            if save_results:
                output_path = self._save_interpretable_results(results, data_path)
                results['output_path'] = output_path
            
            self.logger.info("✅ Interpretable prediction completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"❌ Prediction failed: {e}")
            self.logger.error(traceback.format_exc())
            self.performance_tracker.record_prediction(success=False)
            raise
    
    def predict_batch(self, data_files: List[str], save_individual: bool = True, 
                     save_batch_summary: bool = True) -> Dict[str, Any]:
        """
        Generate interpretable predictions for multiple files - Batch processing.
        Enhanced batch processing with comprehensive results.
        """
        self.logger.info(f"Starting batch prediction for {len(data_files)} files")
        
        batch_results = {
            'individual_results': [],
            'batch_summary': {},
            'failed_files': [],
            'processing_stats': {}
        }
        
        successful_predictions = 0
        total_processing_time = 0
        
        for i, data_file in enumerate(data_files):
            self.logger.info(f"Processing file {i+1}/{len(data_files)}: {data_file}")
            
            try:
                result = self.predict_with_interpretation(data_file, save_results=save_individual)
                batch_results['individual_results'].append(result)
                successful_predictions += 1
                
                if 'performance' in result:
                    total_processing_time += result['performance'].get('prediction_time', 0)
                    
            except Exception as e:
                self.logger.error(f"Failed to process {data_file}: {e}")
                batch_results['failed_files'].append({
                    'file': data_file,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        # Compile batch summary
        batch_results['batch_summary'] = {
            'total_files': len(data_files),
            'successful_predictions': successful_predictions,
            'failed_predictions': len(batch_results['failed_files']),
            'success_rate': successful_predictions / len(data_files) if data_files else 0,
            'total_processing_time': total_processing_time,
            'average_processing_time': total_processing_time / successful_predictions if successful_predictions > 0 else 0,
            'batch_timestamp': datetime.now().isoformat()
        }
        
        # Save batch summary if requested
        if save_batch_summary:
            batch_output_path = self._save_batch_results(batch_results)
            batch_results['batch_output_path'] = batch_output_path
        
        self.logger.info(f"✓ Batch prediction completed: {successful_predictions}/${len(data_files)} successful")
        return batch_results
    
    def generate_live_prediction(self, live_data_source: str = None) -> Dict[str, Any]:
        """
        Generate live predictions - Config-aware.
        Supports different live data sources based on configuration.
        """
        production_config = self.config.get('production', {})
        
        if not production_config.get('enable_live_trading', False):
            self.logger.warning("Live trading not enabled in configuration")
            return {}
        
        # This would integrate with live data feeds
        # For now, use the most recent data file as simulation
        self.logger.info("Generating live prediction...")
        
        # In practice, this would connect to live data sources
        # like MetaTrader, broker APIs, etc.
        sample_file = self.config['data'].get('training_file', 'data/raw/sample.csv')
        
        if os.path.exists(sample_file):
            results = self.predict_with_interpretation(sample_file, save_results=True)
            results['live_mode'] = True
            return results
        else:
            raise FileNotFoundError(f"No live data available at {sample_file}")
    
    def generate_visualization_report(self, results: Dict[str, Any], 
                                    df_enhanced: pd.DataFrame = None, start_index: Optional[int] = None) -> Optional[str]:
        """Generate visualization report if enabled."""
        if self.visualizer is None:
            return None
        
        try:
            # Generate professional dashboard with candlestick charts
            predictions = results.get('predictions', {})
            
            if df_enhanced is not None:
                # Use professional candlestick dashboard with start_index support
                # Pass the processed df_enhanced for full visualization (but know the prediction point)
                dashboard_path = self.visualizer.create_professional_candlestick_dashboard(
                    df_enhanced, predictions, start_index, results.get('trading_signals', {}), results.get('prediction_context', {})
                )
                self.logger.info(f"📈 Professional candlestick dashboard saved to {dashboard_path}")
                return dashboard_path
            
        except Exception as e:
            self.logger.error(traceback.format_exc())
            self.logger.error(f"Visualization generation failed: {e}")
        
        return None
    
    def _evaluate_predictions(self, predictions: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate predictions using workflow evaluation components."""
        try:
            if hasattr(self, 'evaluator'):
                # This would require ground truth data for proper evaluation
                # For now, return basic evaluation structure
                return {
                    'evaluation_available': False,
                    'reason': 'Ground truth data not available for live predictions',
                    'prediction_quality_indicators': self._compute_quality_indicators(predictions)
                }
            else:
                return {'evaluation_available': False, 'reason': 'Evaluator not initialized'}
        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return {'evaluation_error': str(e)}
    
    def _compute_quality_indicators(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Compute prediction quality indicators."""
        quality = {}
        
        # Confidence-based indicators
        if 'confidence' in predictions:
            confidence_scores = predictions['confidence']
            quality['average_confidence'] = confidence_scores.get('overall', 0.0)
            quality['confidence_consistency'] = 1.0 - np.std([
                confidence_scores.get('direction', 0.0),
                confidence_scores.get('ohlc', 0.0),
                confidence_scores.get('volatility', 0.0)
            ])
        
        # Prediction consistency indicators
        if 'direction' in predictions:
            direction_pred = predictions['direction']
            if isinstance(direction_pred, dict) and 'probabilities' in direction_pred:
                probs = list(direction_pred['probabilities'].values())
                quality['direction_certainty'] = np.max(probs) - np.sort(probs)[-2] if len(probs) > 1 else np.max(probs)
        
        return quality
    
    def _save_batch_results(self, batch_results: Dict[str, Any]) -> str:
        """Save batch prediction results."""
        output_dir = Path(self.config.get('logging', {}).get('prediction_output_dir', 'outputs/predictions'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"batch_prediction_summary_{timestamp}.json"
        output_path = output_dir / output_filename
        
        with open(output_path, 'w') as f:
            json.dump(batch_results, f, indent=2, default=str)
        
        self.logger.info(f"📊 Batch results saved to {output_path}")
        return str(output_path)
    
    def _convert_to_interpretable(self, raw_predictions: Dict[str, Any], df: pd.DataFrame, prediction_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Convert raw model outputs to interpretable trading information."""
        interpretable = {}
        
        # Direction prediction
        if 'direction' in raw_predictions:
            direction_data = raw_predictions['direction']
            
            # Determine scheme-aware class names and labels
            scheme = self.config.get('data', {}).get('direction_classification', 'multi_class')
            if scheme == 'binary':
                class_names = ['DOWN', 'UP']
                display_labels = ['DOWN ↓', 'UP ↑']
                prob_keys = ['down', 'up']
            elif scheme == 'ternary':
                class_names = ['DOWN', 'NEUTRAL', 'UP']
                display_labels = ['DOWN ↓', 'NEUTRAL →', 'UP ↑']
                prob_keys = ['down', 'neutral', 'up']
            else:  # multi_class (4)
                class_names = ['STRONG_DOWN', 'WEAK_DOWN', 'WEAK_UP', 'STRONG_UP']
                display_labels = ['STRONG DOWN ↓↓', 'WEAK DOWN ↓', 'WEAK UP ↑', 'STRONG UP ↑↑']
                prob_keys = ['strong_down', 'weak_down', 'weak_up', 'strong_up']

            if isinstance(direction_data, dict) and 'probabilities' in direction_data:
                probs = direction_data['probabilities']
                # Convert to numpy for downstream operations
                if hasattr(probs, 'detach'):
                    probs = probs.detach().cpu().numpy()
                else:
                    probs = np.asarray(probs)
                prediction_idx = int(np.argmax(probs))
                confidence = float(np.max(probs))

                # Build probability dict with scheme-aware keys
                prob_dict = {}
                for i, key in enumerate(prob_keys):
                    if i < len(probs):
                        # Handle tensor/array elements safely
                        prob_val = probs[i]
                        if isinstance(prob_val, np.ndarray):
                            if prob_val.size == 1:
                                prob_dict[key] = float(prob_val.item())
                            else:
                                prob_dict[key] = float(prob_val[0])
                        elif hasattr(prob_val, 'item'):
                            prob_dict[key] = float(prob_val.item())
                        else:
                            prob_dict[key] = float(prob_val)
                
                interpretable['direction'] = {
                    'prediction': class_names[prediction_idx] if prediction_idx < len(class_names) else 'UNKNOWN',
                    'prediction_label': display_labels[prediction_idx] if prediction_idx < len(display_labels) else 'UNKNOWN',
                    'confidence': confidence,
                    'probabilities': prob_dict,
                    'strength': self._classify_direction_strength(confidence)
                }
            else:
                # Handle raw tensor outputs
                if hasattr(direction_data, 'cpu'):
                    probs = torch.softmax(direction_data, dim=-1).cpu().numpy()
                    if probs.ndim > 1:
                        probs = probs[0]
                    prediction_idx = int(np.argmax(probs))
                    confidence = float(np.max(probs))

                    prob_dict = {}
                    for i, key in enumerate(prob_keys):
                        if i < len(probs):
                            # Handle tensor/array elements safely
                            prob_val = probs[i]
                            if isinstance(prob_val, np.ndarray):
                                if prob_val.size == 1:
                                    prob_dict[key] = float(prob_val.item())
                                else:
                                    prob_dict[key] = float(prob_val[0])
                            elif hasattr(prob_val, 'item'):
                                prob_dict[key] = float(prob_val.item())
                            else:
                                prob_dict[key] = float(prob_val)

                    interpretable['direction'] = {
                        'prediction': class_names[prediction_idx] if prediction_idx < len(class_names) else 'UNKNOWN',
                        'prediction_label': display_labels[prediction_idx] if prediction_idx < len(display_labels) else 'UNKNOWN',
                        'confidence': confidence,
                        'probabilities': prob_dict,
                        'strength': self._classify_direction_strength(confidence)
                    }
        
        # OHLC predictions
        if 'ohlc' in raw_predictions:
            ohlc_data = raw_predictions['ohlc']
            current_price = float(df['close'].iloc[-1])
            
            # Handle both tensor and numpy array formats
            if hasattr(ohlc_data, 'cpu'):
                ohlc_pred = ohlc_data.cpu().numpy()
            else:
                ohlc_pred = ohlc_data
            
            if len(ohlc_pred.shape) > 1:
                ohlc_pred = ohlc_pred[0]  # Take first sample
            
            # Convert to actual prices
            forecast_horizon = self.config['data'].get('forecast_horizon', 4)
            interpretable['ohlc'] = {
                'predictions': [],
                'price_changes': [],
                'price_targets': []
            }
            
            # Handle quantile predictions (shape: [forecast_horizon, 4, num_quantiles])
            if len(ohlc_pred.shape) == 3:
                # Generate proper timestamps for future candles (15-minute intervals)
                if prediction_context:
                    current_timestamp = prediction_context['prediction_timestamp']
                    current_price = prediction_context['prediction_price']
                else:
                    current_timestamp = df.index[-1] if hasattr(df.index, 'to_pydatetime') else pd.Timestamp.now()
                    current_price = float(df['close'].iloc[-1])
                timeframe = self.config['features'].get('base_timeframe', '15min')
                candle_duration_minutes = self._parse_timeframe_to_minutes(timeframe)
                
                # Quantile predictions: [forecast_horizon, 4, num_quantiles]
                for i in range(min(forecast_horizon, ohlc_pred.shape[0])):
                    if ohlc_pred.shape[1] >= 4:
                        # Take the median quantile (middle one)
                        median_idx = ohlc_pred.shape[2] // 2
                        o, h, l, c = ohlc_pred[i, :4, median_idx]
                        
                        # Convert to actual prices (assuming normalized)
                        predicted_price = current_price * (1 + c)
                        price_change_pct = c * 100
                        
                        # Calculate timestamp for this forecasted candle
                        forecast_timestamp = current_timestamp + pd.Timedelta(minutes=candle_duration_minutes * (i + 1))
                        
                        interpretable['ohlc']['predictions'].append({
                            'candle': i + 1,
                            'timestamp': forecast_timestamp.isoformat(),
                            'time_label': forecast_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                            'relative_time': f"+{(i + 1) * candle_duration_minutes}m",
                            'open': round(current_price * (1 + o), 2),
                            'high': round(current_price * (1 + h), 2),
                            'low': round(current_price * (1 + l), 2),
                            'close': round(predicted_price, 2),
                            'predicted_price': round(predicted_price, 2),
                            'price_change_pct': round(price_change_pct, 2)
                        })
                        
                        interpretable['ohlc']['price_changes'].append(round(price_change_pct, 2))
                        interpretable['ohlc']['price_targets'].append(round(predicted_price, 2))
            
            elif len(ohlc_pred.shape) == 1:
                # Generate timestamps for flattened format
                if prediction_context:
                    current_timestamp = prediction_context['prediction_timestamp']
                    current_price = prediction_context['prediction_price']
                else:
                    current_timestamp = df.index[-1] if hasattr(df.index, 'to_pydatetime') else pd.Timestamp.now()
                    current_price = float(df['close'].iloc[-1])
                timeframe = self.config['features'].get('base_timeframe', '15min')
                candle_duration_minutes = self._parse_timeframe_to_minutes(timeframe)
                
                # Flattened format: [O1, H1, L1, C1, O2, H2, L2, C2, ...]
                for i in range(forecast_horizon):
                    start_idx = i * 4
                    if start_idx + 3 < len(ohlc_pred):
                        o, h, l, c = ohlc_pred[start_idx:start_idx+4]
                        
                        # Convert to actual prices (assuming percentage changes)
                        predicted_price = current_price * (1 + c)
                        price_change_pct = c * 100
                        
                        # Calculate timestamp for this forecasted candle
                        forecast_timestamp = current_timestamp + pd.Timedelta(minutes=candle_duration_minutes * (i + 1))
                        
                        interpretable['ohlc']['predictions'].append({
                            'candle': i + 1,
                            'timestamp': forecast_timestamp.isoformat(),
                            'time_label': forecast_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                            'relative_time': f"+{(i + 1) * candle_duration_minutes}m",
                            'open': round(current_price * (1 + o), 2),
                            'high': round(current_price * (1 + h), 2),
                            'low': round(current_price * (1 + l), 2),
                            'close': round(predicted_price, 2),
                            'predicted_price': round(predicted_price, 2),
                            'price_change_pct': round(price_change_pct, 2)
                        })
                        
                        interpretable['ohlc']['price_changes'].append(round(price_change_pct, 2))
                        interpretable['ohlc']['price_targets'].append(round(predicted_price, 2))
            
            elif len(ohlc_pred.shape) == 2:
                # Generate timestamps for 2D format
                if prediction_context:
                    current_timestamp = prediction_context['prediction_timestamp']
                    current_price = prediction_context['prediction_price']
                else:
                    current_timestamp = df.index[-1] if hasattr(df.index, 'to_pydatetime') else pd.Timestamp.now()
                    current_price = float(df['close'].iloc[-1])
                timeframe = self.config['features'].get('base_timeframe', '15min')
                candle_duration_minutes = self._parse_timeframe_to_minutes(timeframe)
                
                # 2D format: [forecast_horizon, 4] or [forecast_horizon, features]
                for i in range(min(forecast_horizon, ohlc_pred.shape[0])):
                    if ohlc_pred.shape[1] >= 4:
                        o, h, l, c = ohlc_pred[i][:4]
                        
                        # Convert to actual prices
                        predicted_price = current_price * (1 + c)
                        price_change_pct = c * 100
                        
                        # Calculate timestamp for this forecasted candle
                        forecast_timestamp = current_timestamp + pd.Timedelta(minutes=candle_duration_minutes * (i + 1))
                        
                        interpretable['ohlc']['predictions'].append({
                            'candle': i + 1,
                            'timestamp': forecast_timestamp.isoformat(),
                            'time_label': forecast_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                            'relative_time': f"+{(i + 1) * candle_duration_minutes}m",
                            'open': round(current_price * (1 + o), 2),
                            'high': round(current_price * (1 + h), 2),
                            'low': round(current_price * (1 + l), 2),
                            'close': round(predicted_price, 2),
                            'predicted_price': round(predicted_price, 2),
                            'price_change_pct': round(price_change_pct, 2)
                        })
                        
                        interpretable['ohlc']['price_changes'].append(round(price_change_pct, 2))
                        interpretable['ohlc']['price_targets'].append(round(predicted_price, 2))
            
            else:
                self.logger.warning(f"Unexpected OHLC prediction shape: {ohlc_pred.shape}")
                interpretable['ohlc'] = {
                    'predictions': [],
                    'price_changes': [],
                    'price_targets': [],
                    'error': f"Unexpected shape: {ohlc_pred.shape}"
                }
        
        # Volatility predictions
        if 'volatility' in raw_predictions:
            vol_data = raw_predictions['volatility']
            current_atr = float(df.get('atr_14', df.get('atr', pd.Series([0.01]))).iloc[-1])
            
            if hasattr(vol_data, 'cpu'):
                vol_pred = vol_data.cpu().numpy()
                if len(vol_pred.shape) > 1:
                    vol_pred = vol_pred[0]  # Take first sample
                
                interpretable['volatility'] = {
                    'predictions': [float(v) for v in vol_pred],
                    'current_atr': current_atr,
                    'volatility_trend': self._analyze_volatility_trend(vol_pred),
                    'risk_level': self._classify_risk_level(vol_pred, current_atr)
                }
        
        # Confidence scores
        if 'confidence_scores' in raw_predictions:
            conf_scores = raw_predictions['confidence_scores']
            interpretable['confidence'] = {
                'overall': float(np.mean(list(conf_scores.values()))),
                'direction': float(conf_scores.get('direction', 0.0)),
                'ohlc': float(conf_scores.get('ohlc', 0.0)),
                'volatility': float(conf_scores.get('volatility', 0.0)),
                'reliability': self._classify_reliability(np.mean(list(conf_scores.values())))
            }
        
        return interpretable
    
    def _generate_comprehensive_signals(self, predictions: Dict[str, Any], 
                                      current_price: float, current_atr: float,
                                      timestamp: pd.Timestamp, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive trading signals with clear interpretation."""
        signals = {
            'primary_signal': None,
            'entry_signals': [],
            'exit_signals': [],
            'risk_parameters': {},
            'market_analysis': {}
        }
        
        # Primary direction signal
        if 'direction' in predictions:
            direction_info = predictions['direction']
            confidence = direction_info.get('confidence', 0.0)
            prediction = direction_info.get('prediction', 'UNKNOWN')
            strength = direction_info.get('strength', 'WEAK')
            
            # Generate entry signal if confidence is high enough
            min_confidence = self.config.get('risk_management', {}).get('basic', {}).get('min_confidence', 40) / 100
            
            if confidence >= min_confidence and prediction in ['UP', 'DOWN']:
                entry_signal = self._create_entry_signal(
                    prediction, confidence, current_price, current_atr, predictions
                )
                signals['primary_signal'] = entry_signal
                signals['entry_signals'].append(entry_signal)
        
        # OHLC-based signals
        if 'ohlc' in predictions:
            ohlc_signals = self._generate_ohlc_signals(predictions['ohlc'], current_price, current_atr)
            signals['entry_signals'].extend(ohlc_signals)
        
        # Volatility-based risk parameters
        if 'volatility' in predictions:
            vol_info = predictions['volatility']
            signals['risk_parameters'] = self._calculate_risk_parameters(
                vol_info, current_atr, current_price
            )
        
        # Market analysis
        signals['market_analysis'] = self._analyze_market_conditions(df, predictions)
        
        return signals
    
    def _analyze_market_conditions(self, df: pd.DataFrame, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze current market conditions."""
        try:
            # Basic market analysis
            current_price = float(df['close'].iloc[-1])
            price_change_1h = self._calculate_price_change(df, self.candles_per_hour)  # ✅ FIXED
            volatility_1h = self._calculate_volatility(df, self.candles_per_hour)
            trend_strength = self._calculate_trend_strength(df)
            
            # Volume analysis
            volume_analysis = {}
            if 'volume' in df.columns:
                current_volume = float(df['volume'].iloc[-1])
                avg_volume = float(df['volume'].rolling(20).mean().iloc[-1])
                volume_analysis = {
                    'current_volume': current_volume,
                    'avg_volume_20': avg_volume,
                    'volume_ratio': current_volume / avg_volume if avg_volume > 0 else 1.0,
                    'volume_trend': 'HIGH' if current_volume > avg_volume * 1.5 else 'NORMAL' if current_volume > avg_volume * 0.5 else 'LOW'
                }
            
            # Market regime detection
            market_regime = self._detect_market_regime(df)
            
            # Technical indicators analysis
            technical_analysis = {}
            if 'rsi_14' in df.columns:
                rsi = float(df['rsi_14'].iloc[-1])
                technical_analysis['rsi'] = {
                    'value': rsi,
                    'signal': 'OVERSOLD' if rsi < 30 else 'OVERBOUGHT' if rsi > 70 else 'NEUTRAL'
                }
            
            if 'bb_upper_20' in df.columns and 'bb_lower_20' in df.columns:
                bb_upper = float(df['bb_upper_20'].iloc[-1])
                bb_lower = float(df['bb_lower_20'].iloc[-1])
                bb_position = (current_price - bb_lower) / (bb_upper - bb_lower) if bb_upper > bb_lower else 0.5
                technical_analysis['bollinger_bands'] = {
                    'position': bb_position,
                    'signal': 'UPPER' if bb_position > 0.8 else 'LOWER' if bb_position < 0.2 else 'MIDDLE'
                }
            
            return {
                'price_analysis': {
                    'current_price': current_price,
                    'price_change_1h': price_change_1h,
                    'volatility_1h': volatility_1h,
                    'trend_strength': trend_strength
                },
                'volume_analysis': volume_analysis,
                'market_regime': market_regime,
                'technical_analysis': technical_analysis,
                'overall_sentiment': self._determine_overall_sentiment(
                    price_change_1h, volatility_1h, trend_strength, volume_analysis, technical_analysis
                )
            }
            
        except Exception as e:
            self.logger.error(f"Market analysis failed: {e}")
            return {
                'error': str(e),
                'overall_sentiment': 'UNKNOWN'
            }
    
    def _determine_overall_sentiment(self, price_change: float, volatility: float, 
                                   trend_strength: str, volume_analysis: Dict, 
                                   technical_analysis: Dict) -> str:
        """Determine overall market sentiment."""
        sentiment_score = 0
        
        # Price change sentiment
        if price_change > 1.0:
            sentiment_score += 2
        elif price_change > 0.5:
            sentiment_score += 1
        elif price_change < -1.0:
            sentiment_score -= 2
        elif price_change < -0.5:
            sentiment_score -= 1
        
        # Trend strength sentiment
        if trend_strength == 'STRONG':
            sentiment_score += 1
        elif trend_strength == 'WEAK':
            sentiment_score -= 1
        
        # Volume sentiment
        if volume_analysis.get('volume_trend') == 'HIGH':
            sentiment_score += 1
        elif volume_analysis.get('volume_trend') == 'LOW':
            sentiment_score -= 1
        
        # Technical sentiment
        if 'rsi' in technical_analysis:
            rsi_signal = technical_analysis['rsi']['signal']
            if rsi_signal == 'OVERSOLD':
                sentiment_score += 1
            elif rsi_signal == 'OVERBOUGHT':
                sentiment_score -= 1
        
        # Determine overall sentiment
        if sentiment_score >= 3:
            return 'VERY_BULLISH'
        elif sentiment_score >= 1:
            return 'BULLISH'
        elif sentiment_score <= -3:
            return 'VERY_BEARISH'
        elif sentiment_score <= -1:
            return 'BEARISH'
        else:
            return 'NEUTRAL'
    
    def _generate_ohlc_signals(self, ohlc_predictions: Dict[str, Any], 
                             current_price: float, current_atr: float) -> List[Dict[str, Any]]:
        """Generate OHLC-based trading signals."""
        signals = []
        
        if 'predictions' in ohlc_predictions:
            predictions = ohlc_predictions['predictions']
            
            for i, pred in enumerate(predictions):
                if i >= 4:  # Limit to first 4 predictions
                    break
                
                predicted_price = pred.get('predicted_price', current_price)
                price_change_pct = pred.get('price_change_pct', 0)
                
                # Generate signal based on predicted price change
                if abs(price_change_pct) > 0.5:  # 0.5% threshold
                    signal_type = 'BUY' if price_change_pct > 0 else 'SELL'
                    confidence = min(abs(price_change_pct) / 2.0, 1.0)  # Scale confidence
                    
                    # Calculate levels
                    if signal_type == 'BUY':
                        entry_price = current_price
                        stop_loss = current_price - (current_atr * 1.5)
                        take_profit = predicted_price
                    else:
                        entry_price = current_price
                        stop_loss = current_price + (current_atr * 1.5)
                        take_profit = predicted_price
                    
                    signals.append({
                        'signal_type': signal_type,
                        'confidence': confidence,
                        'entry_price': round(entry_price, 2),
                        'stop_loss': round(stop_loss, 2),
                        'take_profit': round(take_profit, 2),
                        'predicted_price': round(predicted_price, 2),
                        'price_change_pct': round(price_change_pct, 2),
                        'candle': i + 1
                    })
        
        return signals
    
    def _calculate_risk_parameters(self, vol_info: Dict[str, Any], 
                                 current_atr: float, current_price: float) -> Dict[str, Any]:
        """Calculate risk parameters based on volatility predictions."""
        risk_params = {
            'volatility_level': vol_info.get('risk_level', 'MEDIUM'),
            'volatility_trend': vol_info.get('trend', 'stable'),
            'current_atr': current_atr,
            'atr_ratio': current_atr / current_price if current_price > 0 else 0
        }
        
        # Adjust position sizing based on volatility
        base_risk = 0.02  # 2% base risk
        if risk_params['volatility_level'] == 'HIGH':
            risk_params['position_size_multiplier'] = 0.5
            risk_params['stop_loss_multiplier'] = 2.0
        elif risk_params['volatility_level'] == 'LOW':
            risk_params['position_size_multiplier'] = 1.5
            risk_params['stop_loss_multiplier'] = 1.2
        else:  # MEDIUM
            risk_params['position_size_multiplier'] = 1.0
            risk_params['stop_loss_multiplier'] = 1.5
        
        risk_params['adjusted_position_size'] = base_risk * risk_params['position_size_multiplier']
        risk_params['adjusted_stop_loss'] = current_atr * risk_params['stop_loss_multiplier']
        
        return risk_params
    
    def _assess_overall_risk(self, signals: Dict[str, Any], predictions: Dict[str, Any]) -> str:
        """Assess overall risk level."""
        risk_factors = []
        
        # Check signal confidence
        primary_signal = signals.get('primary_signal')
        if primary_signal and primary_signal.get('confidence', 0) < 0.6:
            risk_factors.append('low_confidence')
        
        # Check volatility
        if 'volatility' in predictions:
            vol_info = predictions['volatility']
            if vol_info.get('risk_level') == 'HIGH':
                risk_factors.append('high_volatility')
        
        # Check market regime
        market_analysis = signals.get('market_analysis', {})
        if market_analysis.get('overall_sentiment') in ['VERY_BEARISH', 'VERY_BULLISH']:
            risk_factors.append('extreme_sentiment')
        
        # Determine overall risk
        if len(risk_factors) >= 3:
            return 'HIGH'
        elif len(risk_factors) >= 1:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _get_risk_recommendation(self, signals: Dict[str, Any]) -> str:
        """Get risk management recommendation."""
        primary_signal = signals.get('primary_signal')
        if not primary_signal:
            return 'NO_SIGNAL'
        
        confidence = primary_signal.get('confidence', 0)
        risk_reward = primary_signal.get('risk_reward_ratio', 0)
        
        if confidence < 0.5:
            return 'AVOID_TRADE'
        elif confidence < 0.7 or risk_reward < 2.0:
            return 'REDUCE_POSITION_SIZE'
        elif confidence >= 0.8 and risk_reward >= 3.0:
            return 'PROCEED_WITH_FULL_POSITION'
        else:
            return 'PROCEED_WITH_CAUTION'
    
    def _identify_risk_factors(self, signals: Dict[str, Any], predictions: Dict[str, Any]) -> List[str]:
        """Identify specific risk factors."""
        risk_factors = []
        
        # Low confidence
        primary_signal = signals.get('primary_signal')
        if primary_signal and primary_signal.get('confidence', 0) < 0.6:
            risk_factors.append('low_confidence')
        
        # High volatility
        if 'volatility' in predictions:
            vol_info = predictions['volatility']
            if vol_info.get('risk_level') == 'HIGH':
                risk_factors.append('high_volatility')
        
        # Poor risk-reward ratio
        if primary_signal and primary_signal.get('risk_reward_ratio', 0) < 2.0:
            risk_factors.append('poor_risk_reward')
        
        # Market regime risks
        market_analysis = signals.get('market_analysis', {})
        sentiment = market_analysis.get('overall_sentiment', 'NEUTRAL')
        if sentiment in ['VERY_BEARISH', 'VERY_BULLISH']:
            risk_factors.append('extreme_market_sentiment')
        
        return risk_factors
    
    def _create_entry_signal(self, direction: str, confidence: float, 
                           current_price: float, current_atr: float,
                           predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Create a detailed entry signal."""
        # Risk management parameters
        risk_config = self.config.get('risk_management', {})
        atr_multiplier_sl = risk_config.get('atr_stop_loss_multiplier', 1.8)
        atr_multiplier_tp = risk_config.get('atr_take_profit_multiplier', 4.5)
        
        # Calculate levels
        if direction == 'UP':
            entry_price = current_price
            stop_loss = current_price - (current_atr * atr_multiplier_sl)
            take_profit = current_price + (current_atr * atr_multiplier_tp)
            signal_type = 'BUY'
        else:  # DOWN
            entry_price = current_price
            stop_loss = current_price + (current_atr * atr_multiplier_sl)
            take_profit = current_price - (current_atr * atr_multiplier_tp)
            signal_type = 'SELL'
        
        # Calculate risk-reward ratio
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        risk_reward_ratio = reward / risk if risk > 0 else 0
        
        # Position sizing based on confidence and volatility
        base_risk = risk_config.get('base_risk_percentage', 0.015)
        confidence_multiplier = min(confidence * 2, 1.0)  # Scale confidence to 0-1
        position_size = base_risk * confidence_multiplier
        
        return {
            'signal_type': signal_type,
            'direction': direction,
            'confidence': confidence,
            'entry_price': round(entry_price, 2),
            'stop_loss': round(stop_loss, 2),
            'take_profit': round(take_profit, 2),
            'risk_amount': round(risk, 2),
            'reward_amount': round(reward, 2),
            'risk_reward_ratio': round(risk_reward_ratio, 2),
            'position_size_pct': round(position_size * 100, 2),
            'timestamp': datetime.now().isoformat(),
            'reasoning': self._generate_signal_reasoning(direction, confidence, predictions)
        }
    
    def _generate_signal_reasoning(self, direction: str, confidence: float, 
                                predictions: Dict[str, Any]) -> str:
        """Generate human-readable reasoning for the signal."""
        reasoning_parts = []
        
        # Direction reasoning
        if direction == 'UP':
            reasoning_parts.append("Bullish momentum detected")
        elif direction == 'DOWN':
            reasoning_parts.append("Bearish momentum detected")
        
        # Confidence reasoning
        if confidence >= 0.8:
            reasoning_parts.append("High confidence prediction")
        elif confidence >= 0.6:
            reasoning_parts.append("Moderate confidence prediction")
        else:
            reasoning_parts.append("Low confidence prediction")
        
        # Additional factors
        if 'volatility' in predictions:
            vol_trend = predictions['volatility'].get('volatility_trend', 'stable')
            if vol_trend == 'increasing':
                reasoning_parts.append("Volatility increasing - higher risk")
            elif vol_trend == 'decreasing':
                reasoning_parts.append("Volatility decreasing - lower risk")
        
        return " | ".join(reasoning_parts)
    
    def _apply_risk_management(self, signals: Dict[str, Any], 
                            current_price: float, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Apply comprehensive risk management to signals."""
        risk_managed = signals.copy()
        
        # Get risk management configuration
        risk_config = self.config.get('risk_management', {})
        
        # Apply position size limits
        max_position_pct = risk_config.get('max_single_position_pct', 0.20)
        max_total_exposure = risk_config.get('max_total_exposure_pct', 0.80)
        
        # Adjust signals based on risk parameters
        for signal in risk_managed.get('entry_signals', []):
            if signal and 'position_size_pct' in signal:
                # Limit position size
                signal['position_size_pct'] = min(
                    signal['position_size_pct'], 
                    max_position_pct * 100
                )
                
                # Add risk warnings
                if signal['risk_reward_ratio'] < 2.0:
                    signal['risk_warning'] = "Low risk-reward ratio"
                
                if signal['confidence'] < 0.7:
                    signal['risk_warning'] = "Low confidence signal"
        
        # Add overall risk assessment
        risk_managed['risk_assessment'] = {
            'overall_risk_level': self._assess_overall_risk(signals, predictions),
            'recommended_action': self._get_risk_recommendation(signals),
            'risk_factors': self._identify_risk_factors(signals, predictions)
        }
        
        return risk_managed
    
    def _classify_direction_strength(self, confidence: float) -> str:
        """Classify the strength of direction prediction."""
        if confidence >= 0.8:
            return 'VERY_STRONG'
        elif confidence >= 0.7:
            return 'STRONG'
        elif confidence >= 0.6:
            return 'MODERATE'
        elif confidence >= 0.5:
            return 'WEAK'
        else:
            return 'VERY_WEAK'
    
    def _classify_reliability(self, confidence: float) -> str:
        """Classify prediction reliability."""
        if confidence >= 0.8:
            return 'HIGH'
        elif confidence >= 0.6:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _analyze_volatility_trend(self, vol_predictions: np.ndarray) -> str:
        """Analyze volatility trend from predictions."""
        if len(vol_predictions) < 2:
            return 'stable'
        
        # Simple trend analysis
        first_half = np.mean(vol_predictions[:len(vol_predictions)//2])
        second_half = np.mean(vol_predictions[len(vol_predictions)//2:])
        
        if second_half > first_half * 1.1:
            return 'increasing'
        elif second_half < first_half * 0.9:
            return 'decreasing'
        else:
            return 'stable'
    
    def _classify_risk_level(self, vol_predictions: np.ndarray, current_atr: float) -> str:
        """Classify risk level based on volatility predictions."""
        avg_vol = np.mean(vol_predictions)
        
        if avg_vol > current_atr * 1.5:
            return 'HIGH'
        elif avg_vol > current_atr * 1.2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _calculate_price_change(self, df: pd.DataFrame, periods: int) -> float:
        """Calculate price change over specified periods."""
        if len(df) < periods + 1:
            return 0.0
        
        current_price = df['close'].iloc[-1]
        past_price = df['close'].iloc[-periods-1]
        return ((current_price - past_price) / past_price) * 100
    
    def _calculate_volatility(self, df: pd.DataFrame, periods: int) -> float:
        """Calculate volatility over specified periods."""
        if len(df) < periods:
            return 0.0
        
        returns = df['close'].pct_change().dropna()
        if len(returns) < periods:
            return 0.0
        
        return returns.tail(periods).std() * np.sqrt(periods) * 100
    
    def _calculate_trend_strength(self, df: pd.DataFrame) -> str:
        """Calculate trend strength using multiple timeframes."""
        if len(df) < 20:
            return 'UNKNOWN'
        
        # Short-term trend (5 periods)
        short_trend = self._calculate_price_change(df, 5)
        
        # Medium-term trend (20 periods)
        medium_trend = self._calculate_price_change(df, 20)
        
        # Classify trend strength
        if abs(short_trend) > 2 and abs(medium_trend) > 1:
            return 'STRONG'
        elif abs(short_trend) > 1 or abs(medium_trend) > 0.5:
            return 'MODERATE'
        else:
            return 'WEAK'
    
    def _detect_market_regime(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect current market regime."""
        if len(df) < 50:
            return {'regime': 'UNKNOWN', 'confidence': 0.0}
        
        # Calculate regime indicators
        volatility = df['close'].pct_change().std() * 100
        trend = self._calculate_price_change(df, 20)
        
        # Classify regime
        if volatility > 2.0:
            regime = 'HIGH_VOLATILITY'
        elif volatility < 0.5:
            regime = 'LOW_VOLATILITY'
        else:
            regime = 'NORMAL'
        
        # Add trend component
        if abs(trend) > 3:
            regime += '_TRENDING'
        else:
            regime += '_RANGING'
        
        return {
            'regime': regime,
            'volatility': volatility,
            'trend': trend,
            'confidence': min(volatility * 0.5, 1.0)
        }
    
    def _analyze_confidence(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze confidence across all predictions."""
        confidence_analysis = {
            'overall_confidence': 0.0,
            'confidence_breakdown': {},
            'reliability_score': 0.0,
            'recommendations': []
        }
        
        confidences = []
        
        # Direction confidence
        if 'direction' in predictions:
            dir_conf = predictions['direction'].get('confidence', 0.0)
            confidences.append(dir_conf)
            confidence_analysis['confidence_breakdown']['direction'] = dir_conf
        
        # OHLC confidence (if available)
        if 'ohlc' in predictions:
            # Estimate OHLC confidence based on prediction consistency
            ohlc_conf = 0.7  # Placeholder - would need actual confidence
            confidences.append(ohlc_conf)
            confidence_analysis['confidence_breakdown']['ohlc'] = ohlc_conf
        
        # Volatility confidence
        if 'volatility' in predictions:
            vol_conf = 0.8  # Placeholder - would need actual confidence
            confidences.append(vol_conf)
            confidence_analysis['confidence_breakdown']['volatility'] = vol_conf
        
        # Overall confidence
        if confidences:
            confidence_analysis['overall_confidence'] = np.mean(confidences)
            confidence_analysis['reliability_score'] = np.mean(confidences)
        
        # Generate recommendations
        if confidence_analysis['overall_confidence'] < 0.6:
            confidence_analysis['recommendations'].append("Low confidence - consider waiting for better signals")
        elif confidence_analysis['overall_confidence'] > 0.8:
            confidence_analysis['recommendations'].append("High confidence - good signal quality")
        
        return confidence_analysis
    
    def _save_interpretable_results(self, results: Dict[str, Any], data_path: str) -> str:
        """Save interpretable prediction results."""
        output_dir = Path(self.config.get('logging', {}).get('prediction_output_dir', 'outputs/predictions'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename
        data_filename = Path(data_path).stem
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"interpretable_prediction_{data_filename}_{timestamp}.json"
        output_path = output_dir / output_filename
        
        # Save results
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        self.logger.info(f"💾 Interpretable results saved to {output_path}")
        return str(output_path)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Enhanced XAU/USD Trading System - Interpretable Prediction')
    
    # Configuration
    parser.add_argument('--config', '-c', type=str, default=None,
                       help='Configuration file path')
    
    # Models
    parser.add_argument('--model', '-m', type=str, required=True,
                       help='Path to trained model files for ensemble')
    
    # Data input options
    parser.add_argument('--data', '-d', type=str,
                       help='Path to single prediction data file')
    parser.add_argument('--batch', nargs='+',
                       help='Multiple data files for batch prediction')
    parser.add_argument('--live', action='store_true',
                       help='Run live prediction mode')
    
    # Output options
    parser.add_argument('--output-dir', type=str,
                       help='Output directory for results')
    parser.add_argument('--save-individual', action='store_true', default=True,
                       help='Save individual prediction results')
    parser.add_argument('--no-save', action='store_true',
                       help='Disable saving results to files')
    
    # Analysis options
    parser.add_argument('--start-index', type=int, default=None,
                        help='Index to treat as the last actual point for visualization (0-based)')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization reports')
    parser.add_argument('--evaluate', action='store_true',
                       help='Enable comprehensive evaluation')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output with detailed analysis')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Quiet mode - minimal output')
    
    return parser.parse_args()


def main():
    """Main entry point for enhanced interpretable prediction system."""
    args = parse_arguments()

    # Load configuration
    config_path = args.config if args.config else f"{args.model}/config_used.yaml"
    app.boot(config_path)
    config = app.config
    
    try:
        # Initialize interpretable predictor
        predictor = InterpretablePredictor(config)
        
        # Setup ensemble with provided models
        predictor.setup_ensemble_models(args.model)
        
        # Handle different prediction modes
        if args.live:
            # Live prediction mode
            predictor.logger.info("Running in live prediction mode...")
            results = predictor.generate_live_prediction()
            
            if not args.quiet:
                print("\n🔮 LIVE PREDICTION RESULTS")
                print("=" * 50)
                signals = results.get('trading_signals', {})
                primary_signal = signals.get('primary_signal')
                if primary_signal:
                    print(f"Signal: {primary_signal.get('signal_type', 'UNKNOWN')}")
                    print(f"Confidence: {primary_signal.get('confidence', 0):.1%}")
                    if primary_signal.get('entry_price'):
                        print(f"Entry Price: {primary_signal['entry_price']:.2f}")
                    if primary_signal.get('stop_loss'):
                        print(f"Stop Loss: {primary_signal['stop_loss']:.2f}")
                    if primary_signal.get('take_profit'):
                        print(f"Take Profit: {primary_signal['take_profit']:.2f}")
                print("=" * 50)
            
        elif args.batch:
            # Batch prediction mode
            results = predictor.predict_batch(
                args.batch, 
                save_individual=args.save_individual and not args.no_save,
                save_batch_summary=not args.no_save
            )
            
            if not args.quiet:
                summary = results['batch_summary']
                print(f"\n📊 BATCH PREDICTION SUMMARY")
                print("=" * 50)
                print(f"Total Files: {summary['total_files']}")
                print(f"Successful: {summary['successful_predictions']}")
                print(f"Failed: {summary['failed_predictions']}")
                print(f"Success Rate: {summary['success_rate']:.1%}")
                print(f"Avg Processing Time: {summary['average_processing_time']:.2f}s")
                print("=" * 50)
                
                if results['failed_files']:
                    print("\n❌ FAILED FILES:")
                    for failure in results['failed_files']:
                        print(f"  {failure['file']}: {failure['error']}")
                        
        elif args.data:
                    # Generate interpretable predictions
                    results = predictor.predict_with_interpretation(
                    args.data, 
                        save_results=not args.no_save,
                        start_index=args.start_index
                )
        
        if not args.quiet:
            print("\n🔮 INTERPRETABLE PREDICTION RESULTS")
            print("=" * 60)
            
            # Market context
            context = results.get('market_context', {})
            print(f"💰 Current Price: ${context.get('current_price', 'N/A'):.2f}")
            print(f"📊 Current ATR: {context.get('current_atr', 'N/A'):.4f}")
            print(f"📈 Price Change (1h): {context.get('price_change_1h', 0):.2f}%")
            print(f"📊 Volatility (1h): {context.get('volatility_1h', 0):.2f}%")
            print(f"🎯 Trend Strength: {context.get('trend_strength', 'UNKNOWN')}")
            
            # Predictions
            predictions = results.get('predictions', {})
            if 'direction' in predictions:
                direction = predictions['direction']
                print(f"\n🎯 DIRECTION PREDICTION")
                print(f"   Direction: {direction.get('prediction_label', 'UNKNOWN')}")
                print(f"   Confidence: {direction.get('confidence', 0):.1%}")
                print(f"   Strength: {direction.get('strength', 'UNKNOWN')}")
                print(f"   Probabilities:")
                probs = direction.get('probabilities', {})
                for key, value in probs.items():
                    print(f"     {key.capitalize()}: {value:.1%}")
            
            # Trading signals
            signals = results.get('trading_signals', {})
            primary_signal = signals.get('primary_signal')
            if primary_signal:
                print(f"\n🚨 TRADING SIGNAL")
                print(f"   Action: {primary_signal.get('signal_type', 'UNKNOWN')}")
                print(f"   Confidence: {primary_signal.get('confidence', 0):.1%}")
                print(f"   Entry: ${primary_signal.get('entry_price', 0):.2f}")
                print(f"   Stop Loss: ${primary_signal.get('stop_loss', 0):.2f}")
                print(f"   Take Profit: ${primary_signal.get('take_profit', 0):.2f}")
                print(f"   Risk/Reward: {primary_signal.get('risk_reward_ratio', 0):.2f}")
                print(f"   Position Size: {primary_signal.get('position_size_pct', 0):.1f}%")
                print(f"   Reasoning: {primary_signal.get('reasoning', 'N/A')}")
            else:
                print(f"\n⏸️  NO TRADING SIGNAL")
                print(f"   Reason: Insufficient confidence or unclear direction")
            
            # Risk management
            risk_signals = results.get('risk_managed_signals', {})
            risk_assessment = risk_signals.get('risk_assessment', {})
            if risk_assessment:
                print(f"\n⚠️  RISK ASSESSMENT")
                print(f"   Risk Level: {risk_assessment.get('overall_risk_level', 'UNKNOWN')}")
                print(f"   Recommendation: {risk_assessment.get('recommended_action', 'N/A')}")
                risk_factors = risk_assessment.get('risk_factors', [])
                if risk_factors:
                    print(f"   Risk Factors: {', '.join(risk_factors)}")
            
            # Market regime
            regime = results.get('market_regime', {})
            if regime:
                print(f"\n🌍 MARKET REGIME")
                print(f"   Regime: {regime.get('regime', 'UNKNOWN')}")
                print(f"   Confidence: {regime.get('confidence', 0):.1%}")
            
            # Confidence analysis
            confidence = results.get('confidence_analysis', {})
            if confidence:
                print(f"\n🎯 CONFIDENCE ANALYSIS")
                print(f"   Overall: {confidence.get('overall_confidence', 0):.1%}")
                print(f"   Reliability: {confidence.get('reliability_score', 0):.1%}")
                recommendations = confidence.get('recommendations', [])
                if recommendations:
                    print(f"   Recommendations:")
                    for rec in recommendations:
                        print(f"     • {rec}")
            
            print("=" * 60)
            
            # Generate visualization if requested
            if args.visualize and args.data:
                # Load data for visualization
                df = predictor.orchestrator.load_and_preprocess_data(args.data)
                df_enhanced = predictor.orchestrator.engineer_features(df)
                viz_path = predictor.generate_visualization_report(results, df_enhanced, args.start_index)
                if viz_path:
                    print(f"📈 Visualization saved to: {viz_path}")
        
        if args.verbose:
            print(f"\n📁 Results saved to: {results.get('output_path', 'Not saved')}")
            print(f"⏱️  Processing time: {results.get('performance', {}).get('prediction_time', 'N/A')}s")
        
        predictor.logger.info("🎉 Enhanced interpretable prediction completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        print(traceback.format_exc())
        if hasattr(locals(), 'predictor'):
            predictor.logger.error(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
