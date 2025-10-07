"""
Utility functions for consistent preprocessing between training and prediction.
Ensures no data leakage and reproducible results.
"""
import pandas as pd
import numpy as np
import torch
import joblib
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

from data.orchestrator import DataPipelineOrchestrator


class PreprocessingState:
    """
    Manages preprocessing state for consistent train/predict behavior.
    
    Features:
    - Saves and loads scaler state
    - Tracks feature selection
    - Ensures consistent preprocessing between train and predict
    - Validates preprocessing compatibility
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # State variables
        self.scaler = None
        self.selected_features = []
        self.feature_columns = []
        self.preprocessing_metadata = {}
        
        # Configuration
        self.scaler_type = config.get('features', {}).get('scaler_type', 'RobustScaler')
        self.state_dir = Path(config.get('normalization', {}).get('state_dir', 'outputs/normalization'))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        
    def save_state(self, 
                   scaler,
                   selected_features: List[str],
                   feature_columns: List[str],
                   metadata: Dict[str, Any] = None) -> str:
        """
        Save preprocessing state to disk.
        
        Args:
            scaler: Fitted scaler object
            selected_features: List of selected feature names
            feature_columns: List of all feature column names
            metadata: Additional metadata to save
            
        Returns:
            Path to saved state file
        """
        self.scaler = scaler
        self.selected_features = selected_features
        self.feature_columns = feature_columns
        self.preprocessing_metadata = metadata or {}
        
        # Create state dictionary
        state = {
            'scaler': scaler,
            'selected_features': selected_features,
            'feature_columns': feature_columns,
            'scaler_type': self.scaler_type,
            'metadata': self.preprocessing_metadata,
            'config_hash': self._compute_config_hash()
        }
        
        # Save to file
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        state_file = self.state_dir / f"preprocessing_state_{timestamp}.pkl"
        
        joblib.dump(state, state_file)
        
        # Also save latest state
        latest_file = self.state_dir / "preprocessing_state_latest.pkl"
        joblib.dump(state, latest_file)
        
        self.logger.info(f"Preprocessing state saved to {state_file}")
        return str(state_file)
    
    def load_state(self, state_file: Optional[str] = None) -> bool:
        """
        Load preprocessing state from disk.
        
        Args:
            state_file: Path to state file (uses latest if None)
            
        Returns:
            True if state loaded successfully, False otherwise
        """
        if state_file is None:
            state_file = self.state_dir / "preprocessing_state_latest.pkl"
        else:
            state_file = Path(state_file)
        
        if not state_file.exists():
            self.logger.warning(f"Preprocessing state file not found: {state_file}")
            return False
        
        try:
            state = joblib.load(state_file)
            
            # Validate compatibility
            if not self._validate_state_compatibility(state):
                return False
            
            # Load state
            self.scaler = state['scaler']
            self.selected_features = state['selected_features']
            self.feature_columns = state['feature_columns']
            self.preprocessing_metadata = state.get('metadata', {})
            
            self.logger.info(f"Preprocessing state loaded from {state_file}")
            self.logger.info(f"  Scaler: {type(self.scaler).__name__}")
            self.logger.info(f"  Selected features: {len(self.selected_features)}")
            self.logger.info(f"  Total features: {len(self.feature_columns)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load preprocessing state: {e}")
            return False
    
    def _compute_config_hash(self) -> str:
        """Compute hash of relevant config sections for compatibility checking."""
        import hashlib
        import json
        
        # Extract relevant config sections
        relevant_config = {
            'data': self.config.get('data', {}),
            'features': self.config.get('features', {}),
            'normalization': self.config.get('normalization', {})
        }
        
        # Convert to string and hash
        config_str = json.dumps(relevant_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def _validate_state_compatibility(self, state: Dict[str, Any]) -> bool:
        """Validate that loaded state is compatible with current config."""
        issues = []
        
        # Check scaler type
        if state.get('scaler_type') != self.scaler_type:
            issues.append(f"Scaler type mismatch: expected {self.scaler_type}, got {state.get('scaler_type')}")
        
        # Check config compatibility
        current_hash = self._compute_config_hash()
        saved_hash = state.get('config_hash')
        if saved_hash and saved_hash != current_hash:
            self.logger.warning(f"Config hash mismatch: current={current_hash}, saved={saved_hash}")
            # This is a warning, not an error - configs can evolve
        
        if issues:
            self.logger.error(f"State compatibility issues: {issues}")
            return False
        
        return True
    
    def is_ready(self) -> bool:
        """Check if preprocessing state is ready for use."""
        return (
            self.scaler is not None and
            len(self.selected_features) > 0 and
            len(self.feature_columns) > 0
        )
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get summary of current preprocessing state."""
        return {
            'ready': self.is_ready(),
            'scaler_type': type(self.scaler).__name__ if self.scaler else None,
            'num_selected_features': len(self.selected_features),
            'num_total_features': len(self.feature_columns),
            'metadata': self.preprocessing_metadata
        }


class ConsistentPreprocessor:
    """
    Ensures consistent preprocessing between training and prediction.
    
    Features:
    - Automatic state management
    - Validation of preprocessing consistency
    - Error detection for preprocessing mismatches
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize state manager
        self.state = PreprocessingState(config)
        
        # Try to load existing state
        self.state.load_state()
        
    def preprocess_for_training(self, 
                              df: pd.DataFrame,
                              data_pipeline: DataPipelineOrchestrator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocess data for training and save state.
        
        Args:
            df: Input dataframe
            data_pipeline: Data pipeline instance
            
        Returns:
            Tuple of (X, y_direction, y_ohlc, y_volatility)
        """
        self.logger.info("Preprocessing data for training...")
        
        # Create features and targets
        X, y_direction, y_ohlc, y_volatility = data_pipeline.create_sequences_and_targets(df)
        
        # Get preprocessing artifacts
        scaler = data_pipeline.scaler
        selected_features = data_pipeline.selected_features
        feature_columns = data_pipeline.feature_columns
        
        # Save state for consistent prediction
        if scaler is not None:
            metadata = {
                'training_samples': len(X),
                'feature_dimensions': X.shape[2] if len(X.shape) > 2 else X.shape[1],
                'sequence_length': X.shape[1] if len(X.shape) > 2 else 1,
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
            self.state.save_state(scaler, selected_features, feature_columns, metadata)
            self.logger.info("✅ Preprocessing state saved for consistent prediction")
        
        return X, y_direction, y_ohlc, y_volatility
    
    def preprocess_for_prediction(self, 
                                df_enhanced: pd.DataFrame,
                                data_pipeline) -> np.ndarray:
        """
        Preprocess data for prediction using saved training state.
        
        Args:
            df: Input dataframe
            data_pipeline: Data pipeline instance
            
        Returns:
            Preprocessed features array
        """
        self.logger.info("Preprocessing data for prediction...")
        
        # Load preprocessing state if not already loaded
        if not self.state.is_ready():
            if not self.state.load_state():
                raise RuntimeError(
                    "No preprocessing state available. "
                    "Must train model first or provide preprocessing state file."
                )
        
        # Use saved scaler and feature selection
        if hasattr(data_pipeline, 'scaler'):
            self.state.scaler = data_pipeline.scaler
        if hasattr(data_pipeline, 'selected_features'):
            data_pipeline.selected_features = self.state.selected_features
        if hasattr(data_pipeline, 'feature_columns'):
            data_pipeline.feature_columns = self.state.feature_columns
            
        # Create sequences (without targets for prediction)
        sequence_length = self.config['data'].get('sequence_length', 96)
        
        # Get features using saved feature selection
        if self.state.selected_features:
            feature_cols = self.state.selected_features
        else:
            exclude_cols = self.config['data'].get('exclude_columns', [])
            feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
        
        # Handle missing features gracefully
        available_cols = df_enhanced.columns.tolist()
        missing_cols = [col for col in feature_cols if col not in available_cols]
        
        if missing_cols:
            self.logger.warning(f"Missing {len(missing_cols)} features in prediction data: {missing_cols[:10]}{'...' if len(missing_cols) > 10 else ''}")
            
            # Create DataFrame with missing columns filled with zeros
            df_with_missing = df_enhanced.copy()
            for col in missing_cols:
                df_with_missing[col] = 0.0
                self.logger.debug(f"Added missing feature '{col}' with zero values")
            
            feature_data = df_with_missing[feature_cols].values.astype(np.float32)
        else:
            feature_data = df_enhanced[feature_cols].values.astype(np.float32)
        
        # Create sequences for prediction
        if len(feature_data) < sequence_length:
            raise ValueError(f"Insufficient data for prediction: need {sequence_length} samples, have {len(feature_data)}")
        
        # Take the last sequence for prediction
        X = feature_data[-sequence_length:].reshape(1, sequence_length, -1)
        
        # Apply normalization using saved scaler
        if self.state.scaler is not None:
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_normalized = self.state.scaler.transform(X_reshaped)
            X = X_normalized.reshape(X.shape).astype(np.float32)
            
            self.logger.info("✅ Applied saved preprocessing state")
        else:
            self.logger.warning("⚠️  No scaler state available - using raw features")
        
        return X
    
    def validate_preprocessing_consistency(self, 
                                        training_features: np.ndarray,
                                        prediction_features: np.ndarray) -> Dict[str, Any]:
        """
        Validate that training and prediction preprocessing are consistent.
        
        Args:
            training_features: Features from training
            prediction_features: Features from prediction
            
        Returns:
            Validation results
        """
        issues = []
        
        # Check feature dimensions
        train_feature_dim = training_features.shape[-1]
        pred_feature_dim = prediction_features.shape[-1]
        
        if train_feature_dim != pred_feature_dim:
            issues.append(f"Feature dimension mismatch: train={train_feature_dim}, pred={pred_feature_dim}")
        
        # Check feature statistics (rough validation)
        if len(issues) == 0:
            train_stats = {
                'mean': np.mean(training_features),
                'std': np.std(training_features),
                'min': np.min(training_features),
                'max': np.max(training_features)
            }
            
            pred_stats = {
                'mean': np.mean(prediction_features),
                'std': np.std(prediction_features),
                'min': np.min(prediction_features),
                'max': np.max(prediction_features)
            }
            
            # Check if statistics are reasonably similar (allowing for some variation)
            if abs(train_stats['mean'] - pred_stats['mean']) > 2.0:
                issues.append(f"Mean difference too large: train={train_stats['mean']:.3f}, pred={pred_stats['mean']:.3f}")
            
            if abs(train_stats['std'] - pred_stats['std']) > 1.0:
                issues.append(f"Std difference too large: train={train_stats['std']:.3f}, pred={pred_stats['std']:.3f}")
        
        return {
            'consistent': len(issues) == 0,
            'issues': issues,
            'train_stats': train_stats if len(issues) == 0 else {},
            'pred_stats': pred_stats if len(issues) == 0 else {}
        }


def ensure_model_eval_mode(model: torch.nn.Module):
    """Ensure model is in evaluation mode for prediction."""
    model.eval()
    
    # Explicitly set all modules to eval mode
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
            module.eval()


def apply_prediction_postprocessing(predictions: Dict[str, Any],
                                   config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply post-processing to model predictions.
    
    Args:
        predictions: Raw model predictions (can contain tensors or numpy arrays)
        config: System configuration
        
    Returns:
        Post-processed predictions
    """
    import torch
    import numpy as np
    
    processed = predictions.copy()
    
    # Direction predictions - apply softmax for probabilities
    if 'direction' in predictions:
        direction_logits = predictions['direction']
        
        # Convert to tensor if needed
        if isinstance(direction_logits, np.ndarray):
            direction_logits = torch.FloatTensor(direction_logits)
        
        processed['direction'] = {
            'logits': direction_logits,
            'probabilities': torch.softmax(direction_logits, dim=-1),
            'predictions': torch.argmax(direction_logits, dim=-1)
        }
    
    # OHLC predictions - ensure quantiles are ordered
    if 'ohlc' in predictions:
        ohlc_pred = predictions['ohlc']
        
        # Convert to tensor if needed
        if isinstance(ohlc_pred, np.ndarray):
            ohlc_pred = torch.FloatTensor(ohlc_pred)
        
        if hasattr(ohlc_pred, 'dim') and ohlc_pred.dim() == 4:  # (batch, horizon, 4, num_quantiles)
            # Sort quantiles to ensure non-crossing
            ohlc_sorted, _ = torch.sort(ohlc_pred, dim=-1)
            processed['ohlc'] = ohlc_sorted
        else:
            processed['ohlc'] = ohlc_pred
    
    # Volatility predictions - ensure positive values
    if 'volatility' in predictions:
        vol_pred = predictions['volatility']
        
        # Convert to tensor if needed
        if isinstance(vol_pred, np.ndarray):
            vol_pred = torch.FloatTensor(vol_pred)
        
        if hasattr(vol_pred, 'clamp'):
            processed['volatility'] = torch.clamp(vol_pred, min=1e-6)
        else:
            processed['volatility'] = vol_pred
    
    return processed


class ThresholdCalibrator:
    """
    Calibrates decision thresholds for optimal performance.
    
    Features:
    - Validation-based threshold optimization
    - Per-horizon threshold calibration
    - Metric-specific optimization (F1, accuracy, etc.)
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Calibration state
        self.thresholds = {}
        self.calibration_metrics = {}
        
        # Configuration
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.forecast_horizon = config['data'].get('forecast_horizon', 4)
        
    def calibrate_thresholds(self,
                           val_predictions: torch.Tensor,
                           val_targets: torch.Tensor,
                           metric: str = 'f1') -> Dict[int, float]:
        """
        Calibrate decision thresholds on validation data.
        
        Args:
            val_predictions: Validation predictions (logits or probabilities)
            val_targets: Validation targets
            metric: Metric to optimize ('f1', 'accuracy', 'balanced_accuracy')
            
        Returns:
            Dictionary mapping class to optimal threshold
        """
        from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
        from utils.target_utils import get_num_classes_for_scheme
        
        num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        # Convert to probabilities if needed
        if val_predictions.dim() > 1 and val_predictions.size(-1) > 1:
            probs = torch.softmax(val_predictions, dim=-1)
        else:
            probs = val_predictions
        
        probs = probs.detach().cpu().numpy()
        targets = val_targets.detach().cpu().numpy() if isinstance(val_targets, torch.Tensor) else val_targets
        
        # For multi-class, optimize confidence threshold
        best_threshold = 0.5
        best_score = 0.0
        
        # Try different confidence thresholds
        for threshold in np.arange(0.3, 0.9, 0.05):
            # Apply threshold - only predict if max probability > threshold
            max_probs = np.max(probs, axis=1)
            confident_mask = max_probs >= threshold
            
            if np.sum(confident_mask) == 0:
                continue  # Skip if no confident predictions
            
            pred_classes = np.argmax(probs, axis=1)
            confident_preds = pred_classes[confident_mask]
            confident_targets = targets[confident_mask]
            
            # Compute metric
            if metric == 'f1':
                score = f1_score(confident_targets, confident_preds, average='macro', zero_division=0)
            elif metric == 'accuracy':
                score = accuracy_score(confident_targets, confident_preds)
            elif metric == 'balanced_accuracy':
                score = balanced_accuracy_score(confident_targets, confident_preds)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        # Store calibrated threshold
        self.thresholds['confidence'] = best_threshold
        self.calibration_metrics[metric] = best_score
        
        self.logger.info(f"Calibrated confidence threshold: {best_threshold:.3f} ({metric}={best_score:.3f})")
        
        return {'confidence': best_threshold}
    
    def apply_thresholds(self, 
                        predictions: torch.Tensor,
                        return_confidence: bool = True) -> Dict[str, torch.Tensor]:
        """
        Apply calibrated thresholds to predictions.
        
        Args:
            predictions: Model predictions (logits or probabilities)
            return_confidence: Whether to return confidence scores
            
        Returns:
            Dictionary with thresholded predictions
        """
        # Convert to probabilities
        if predictions.dim() > 1 and predictions.size(-1) > 1:
            probs = torch.softmax(predictions, dim=-1)
        else:
            probs = predictions
        
        # Get class predictions
        pred_classes = torch.argmax(probs, dim=-1)
        max_probs = torch.max(probs, dim=-1)[0]
        
        # Apply confidence threshold if available
        confidence_threshold = self.thresholds.get('confidence', 0.5)
        confident_mask = max_probs >= confidence_threshold
        
        # Set low-confidence predictions to neutral class
        neutral_class = 1  # Neutral class index
        thresholded_preds = torch.where(confident_mask, pred_classes, neutral_class)
        
        result = {
            'predictions': thresholded_preds,
            'confident_mask': confident_mask,
            'confidence_threshold': confidence_threshold
        }
        
        if return_confidence:
            result['confidence_scores'] = max_probs
            result['probabilities'] = probs
        
        return result
    
    def save_calibration(self, save_path: str):
        """Save calibrated thresholds."""
        calibration_data = {
            'thresholds': self.thresholds,
            'metrics': self.calibration_metrics,
            'config_info': {
                'direction_scheme': self.direction_scheme,
                'forecast_horizon': self.forecast_horizon
            }
        }
        
        import json
        with open(save_path, 'w') as f:
            json.dump(calibration_data, f, indent=2)
        
        self.logger.info(f"Threshold calibration saved to {save_path}")
    
    def load_calibration(self, load_path: str) -> bool:
        """Load calibrated thresholds."""
        try:
            import json
            with open(load_path, 'r') as f:
                calibration_data = json.load(f)
            
            self.thresholds = calibration_data.get('thresholds', {})
            self.calibration_metrics = calibration_data.get('metrics', {})
            
            self.logger.info(f"Threshold calibration loaded from {load_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load threshold calibration: {e}")
            return False

