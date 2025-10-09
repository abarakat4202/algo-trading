#!/usr/bin/env python3
"""
Advanced Ensemble Methods for Financial Forecasting (IFinancialModel Compatible)

Refactored to work with IFinancialModel interface:
- Accepts List[IFinancialModel] instead of List[nn.Module]
- Config-driven ensemble strategies
- Unified prediction interface
- Calibration and uncertainty quantification
- Multiple ensemble methods (weighted, stacking, Bayesian, temporal)

All components are:
- Compatible with IFinancialModel/BaseFinancialModel
- Config-driven (no hardcoded values)
- Registered in EnsembleFactory
- Support mixing different model types
"""
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
import os
from datetime import datetime
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
import pickle
from pathlib import Path

from core import app
from data.interfaces import IDataPipelineOrchestrator
from .interfaces import IFinancialModel, IEnsembleStrategy
from .harmonizer import Harmonizer


from core import _app


class UncertaintyCalibration:
    """Advanced uncertainty calibration techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config  # Store full config for dynamic behavior
        self.temperature_scalers = {}
        self.platt_scalers = {}
        self.isotonic_regressors = {}
        self.is_fitted = False
        app = _app()
        self.logger = app.make("logger", name=__name__)
        
    def fit_temperature_scaling(self, logits: np.ndarray, targets: np.ndarray, 
                               task: str = 'direction') -> float:
        """Fit temperature scaling for better calibration."""
        
        # Convert to torch tensors
        logits_tensor = torch.FloatTensor(logits)
        targets_tensor = torch.LongTensor(targets)
        
        # Initialize temperature parameter
        temperature = nn.Parameter(torch.ones(1) * 1.5)
        optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
        
        def eval():
            optimizer.zero_grad()
            scaled_logits = logits_tensor / temperature
            loss = F.cross_entropy(scaled_logits, targets_tensor)
            loss.backward()
            return loss
        
        # Optimize temperature
        optimizer.step(eval)
        
        # Store calibrated temperature
        optimal_temp = temperature.item()
        self.temperature_scalers[task] = optimal_temp
        
        return optimal_temp
    
    def fit_platt_scaling(self, probs: np.ndarray, targets: np.ndarray, 
                         task: str = 'direction'):
        """Fit Platt scaling for probability calibration.
        - Multi-class: one-vs-rest using per-class probabilities
        - Binary: use positive-class (index 1) probability as single feature
        """
        if len(np.unique(targets)) < 2:
            return

        num_classes = int(np.max(targets)) + 1 if len(targets) > 0 else (probs.shape[1] if probs.ndim > 1 else 2)

        # Multi-class case (3+ classes)
        if num_classes > 2:
            scalers = {}
            for class_id in range(num_classes):
                binary_targets = (targets == class_id).astype(int)
                class_probs = probs[:, class_id] if probs.ndim > 1 else probs
                scaler = LogisticRegression()
                scaler.fit(class_probs.reshape(-1, 1), binary_targets)
                scalers[class_id] = scaler
            self.platt_scalers[task] = scalers
            return

        # Binary case (ensure 1D feature: positive-class probability)
        if probs.ndim > 1:
            # If provided a (N,2) matrix, take column 1 as P(class=1)
            pos_probs = probs[:, 1] if probs.shape[1] >= 2 else probs.squeeze()
        else:
            pos_probs = probs

        scaler = LogisticRegression()
        scaler.fit(pos_probs.reshape(-1, 1), targets)
        self.platt_scalers[task] = scaler
    
    def fit_isotonic_regression(self, predictions: np.ndarray, targets: np.ndarray, 
                               task: str = 'ohlc'):
        """Fit isotonic regression for quantile calibration - Configuration-aware."""
        # Check if isotonic regression is enabled in configuration
        calibration_config = self.config.get('ensemble', {})
        calibration_methods = calibration_config.get('calibration_methods', [])
        
        if 'isotonic_regression' not in calibration_methods:
            self.logger.info("Isotonic regression disabled in configuration, skipping")
            return
        
        # Handle different model output formats based on configuration
        model_configs = self.config.get('models', {})
        
        # Ensure predictions are properly shaped for isotonic regression
        if predictions.ndim > 2:
            # For quantile predictions, handle different possible formats
            if task == 'ohlc':
                # Try to determine the actual quantile structure from the data
                batch_size = predictions.shape[0]
                
                # First, try to infer from common patterns
                possible_quantiles = [5, 7, 9, 3]  # Common quantile numbers
                
                # Find which quantile number gives an integer division
                expected_quantiles = None
                total_features = None
                
                for q in possible_quantiles:
                    if predictions.size % (batch_size * q) == 0:
                        expected_quantiles = q
                        total_features = predictions.size // (batch_size * q)
                        break
                
                # If no perfect fit found, check model configs
                if expected_quantiles is None:
                    for model_name, model_config in model_configs.items():
                        if 'num_quantiles' in model_config:
                            expected_quantiles = model_config['num_quantiles']
                            if predictions.size % (batch_size * expected_quantiles) == 0:
                                total_features = predictions.size // (batch_size * expected_quantiles)
                                break
                
                # If still no fit, use fallback
                if expected_quantiles is None or total_features is None:
                    self.logger.warning(f"Cannot determine quantile structure for predictions shape {predictions.shape}, size {predictions.size}")
                    # Use median of middle dimension as fallback
                    if predictions.ndim == 3:
                        median_idx = predictions.shape[1] // 2 if predictions.shape[1] < predictions.shape[2] else predictions.shape[2] // 2
                        if predictions.shape[1] < predictions.shape[2]:  # (batch, small, large) -> quantiles in dim 1
                            predictions = predictions[:, median_idx, :]
                        else:  # (batch, large, small) -> quantiles in dim 2
                            predictions = predictions[:, :, median_idx]
                    else:
                        # Flatten to 2D as last resort
                        predictions = predictions.reshape(batch_size, -1)
                else:
                    # Successful quantile detection - reshape and extract median
                    try:
                        predictions = predictions.reshape(batch_size, total_features, expected_quantiles)
                        median_idx = expected_quantiles // 2
                        predictions = predictions[:, :, median_idx]
                    except ValueError as e:
                        self.logger.warning(f"Failed to reshape with detected quantiles: {e}")
                        # Fallback: flatten to 2D
                        predictions = predictions.reshape(batch_size, -1)
            else:
                # For non-OHLC tasks, flatten higher dimensions
                predictions = predictions.reshape(predictions.shape[0], -1)
        
        if predictions.ndim == 2 and predictions.shape[1] > 1:
            regressors = {}
            # Only fit regressors for features that exist in both predictions and targets
            max_features = min(predictions.shape[1], targets.shape[1] if targets.ndim > 1 else 1)
            
            # Limit regressors based on configuration to prevent excessive warnings
            max_regressors = calibration_config.get('max_isotonic_regressors', max_features)
            max_features = min(max_features, max_regressors)
            
            for i in range(max_features):
                try:
                    regressor = IsotonicRegression(out_of_bounds='clip')
                    pred_col = predictions[:, i].flatten()  # Ensure 1D
                    target_col = targets[:, i].flatten() if targets.ndim > 1 else targets.flatten()
                    regressor.fit(pred_col, target_col)
                    regressors[i] = regressor
                except Exception as e:
                    if calibration_config.get('log_calibration_warnings', True):
                        self.logger.warning(f"Failed to fit isotonic regression for feature {i}: {e}")
                    continue
            self.isotonic_regressors[task] = regressors
        else:
            try:
                regressor = IsotonicRegression(out_of_bounds='clip')
                pred_flat = predictions.flatten()
                target_flat = targets.flatten()
                regressor.fit(pred_flat, target_flat)
                self.isotonic_regressors[task] = regressor
            except Exception as e:
                self.logger.warning(f"Failed to fit isotonic regression: {e}")
                # Skip isotonic regression if it fails
                self.isotonic_regressors[task] = None
    
    def calibrate_predictions(self, predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply calibration to predictions."""
        calibrated = {}
        
        for task, pred in predictions.items():
            if task == 'direction' and task in self.temperature_scalers:
                # Apply temperature scaling
                temp = self.temperature_scalers[task]
                if isinstance(pred, torch.Tensor):
                    calibrated[task] = F.softmax(pred / temp, dim=-1).numpy()
                else:
                    pred_tensor = torch.FloatTensor(pred)
                    calibrated[task] = F.softmax(pred_tensor / temp, dim=-1).numpy()
                    
            elif task == 'direction' and task in self.platt_scalers:
                # Apply Platt scaling
                scalers = self.platt_scalers[task]
                if isinstance(scalers, dict):
                    # Multi-class case: ensure probabilities per class
                    if pred.ndim > 1:
                        # If logits provided, convert to probabilities
                        pred_tensor = torch.FloatTensor(pred)
                        probs = F.softmax(pred_tensor, dim=-1).numpy()
                    else:
                        # Single column cannot be multi-class; fallback to original
                        probs = pred.reshape(-1, 1)

                    calibrated_probs = np.zeros_like(probs)
                    for class_id, scaler in scalers.items():
                        class_probs = probs[:, class_id].reshape(-1, 1)
                        calibrated_probs[:, class_id] = scaler.predict_proba(class_probs)[:, 1]
                    # Normalize to sum to 1
                    sum_cols = calibrated_probs.sum(axis=1, keepdims=True) + 1e-8
                    calibrated_probs = calibrated_probs / sum_cols
                    calibrated[task] = calibrated_probs
                else:
                    # Binary case: use positive-class probability as feature
                    if pred.ndim > 1:
                        # Convert logits to probabilities and take column 1
                        pred_tensor = torch.FloatTensor(pred)
                        probs = F.softmax(pred_tensor, dim=-1).numpy()
                        pos_probs = probs[:, 1] if probs.shape[1] >= 2 else probs.squeeze()
                    else:
                        pos_probs = pred
                    calibrated[task] = scalers.predict_proba(pos_probs.reshape(-1, 1))[:, 1]
                    
            elif task in self.isotonic_regressors and self.isotonic_regressors[task] is not None:
                # Apply isotonic regression - Configuration-aware
                calibration_config = self.config.get('ensemble', {})
                log_transform_warnings = calibration_config.get('log_transform_warnings', False)  # Default to False to reduce noise
                
                regressors = self.isotonic_regressors[task]
                if isinstance(regressors, dict):
                    calibrated_pred = np.zeros_like(pred)
                    failed_transforms = 0
                    
                    for i, regressor in regressors.items():
                        if regressor is not None and i < pred.shape[1]:
                            try:
                                # Ensure 1D input for isotonic regression
                                input_data = pred[:, i].flatten()
                                transformed = regressor.transform(input_data.reshape(-1, 1))
                                
                                # Ensure output shape matches expected shape
                                if transformed.shape[0] == pred.shape[0]:
                                    calibrated_pred[:, i] = transformed.flatten()
                                else:
                                    if log_transform_warnings:
                                        self.logger.warning(f"Shape mismatch for feature {i}: expected {pred.shape[0]}, got {transformed.shape[0]}")
                                    calibrated_pred[:, i] = pred[:, i]  # Use original if shape mismatch
                                    failed_transforms += 1
                            except Exception as e:
                                if log_transform_warnings:
                                    self.logger.warning(f"Failed to apply isotonic regression for feature {i}: {e}")
                                calibrated_pred[:, i] = pred[:, i]  # Use original if transform fails
                                failed_transforms += 1
                    
                    # Summary logging instead of individual warnings
                    if failed_transforms > 0 and not log_transform_warnings:
                        self.logger.info(f"Isotonic regression: {failed_transforms} features fell back to original predictions")
                    
                    calibrated[task] = calibrated_pred
                else:
                    try:
                        # Handle single regressor case
                        pred_flat = pred.flatten().reshape(-1, 1)
                        transformed = regressors.transform(pred_flat)
                        calibrated[task] = transformed.reshape(pred.shape)
                    except Exception as e:
                        self.logger.warning(f"Failed to apply isotonic regression: {e}")
                        calibrated[task] = pred  # Use original if transform fails
            else:
                # No calibration available
                calibrated[task] = pred
                
        return calibrated


class EnsembleMethod(IEnsembleStrategy):
    """Base class for ensemble methods (IEnsembleStrategy compatible)."""
    
    def __init__(self, models: List[IFinancialModel], weights: Optional[List[float]] = None):
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        # Get device from first model
        self.device = models[0].device if hasattr(models[0], 'device') else torch.device('cpu')
    
    def combine_predictions(self, predictions: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Combine predictions from multiple models (must be implemented by subclasses)."""
        raise NotImplementedError
    
    def combine_uncertainties(self, uncertainties: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Combine uncertainty estimates from multiple models.
        Default implementation: average uncertainties.
        """
        if not uncertainties:
            return {}
        
        combined = {}
        task_names = uncertainties[0].keys()
        
        for task in task_names:
            task_uncertainties = []
            for unc_dict in uncertainties:
                if task in unc_dict and isinstance(unc_dict[task], torch.Tensor):
                    task_uncertainties.append(unc_dict[task])
            
            if task_uncertainties:
                # Average uncertainty across models
                combined[task] = torch.stack(task_uncertainties).mean(dim=0)
        
        return combined
        
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Make ensemble predictions."""
        # Get predictions from all models
        all_predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model.forward(x)
                all_predictions.append(output)
        
        # Combine predictions using strategy-specific logic
        return self.combine_predictions(all_predictions)


class WeightedEnsemble(EnsembleMethod):
    """Weighted ensemble with learnable or fixed weights (IFinancialModel compatible)."""
    
    def __init__(self, models: List[IFinancialModel], weights: Optional[List[float]] = None,
                 learnable_weights: bool = False, forecast_horizon: int = 4, num_quantiles: int = 5):
        super().__init__(models, weights)
        self.learnable_weights = learnable_weights
        self.harmonizer = Harmonizer(forecast_horizon, num_quantiles)
        
        if learnable_weights:
            self.weight_params = nn.Parameter(torch.FloatTensor(self.weights))
    
    def combine_predictions(self, predictions: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Weighted combination of predictions from multiple models with harmonization."""
        # Step 1: Harmonize all predictions to standard format
        harmonized = self.harmonizer.harmonize_batch_predictions(predictions)
        
        # Step 2: Verify harmonization
        is_valid, message = self.harmonizer.verify_harmonization(harmonized)
        if not is_valid:
            raise ValueError(f"Harmonization failed: {message}")
        
        combined = {}
        
        # Get task names from first model (harmonized)
        task_names = harmonized[0].keys()
        
        # Weighted combination for each task
        for task in task_names:
            # Skip non-tensor outputs (interpretability info)
            if not isinstance(harmonized[0].get(task), torch.Tensor):
                continue
            
            if self.learnable_weights:
                weights = F.softmax(self.weight_params, dim=0)
            else:
                weights = torch.FloatTensor(self.weights).to(self.device)
            
            # Combine predictions
            task_predictions = []
            for i, output in enumerate(harmonized):
                if task in output and isinstance(output[task], torch.Tensor):
                    task_predictions.append(output[task] * weights[i])
            
            if task_predictions:
                combined[task] = torch.stack(task_predictions).sum(dim=0)
        
        return combined


class TemporalEnsemble(EnsembleMethod):
    """Temporal ensemble using predictions from multiple recent checkpoints."""
    
    def __init__(self, model_checkpoints: List[str], model_class, config: Dict[str, Any]):
        self.model_checkpoints = model_checkpoints
        self.model_class = model_class
        self.config = config
        self.models = self._load_models()
        super().__init__(self.models)
        
    def _load_models(self) -> List[IFinancialModel]:
        """Load IFinancialModel instances from checkpoints."""
        models = []
        for checkpoint_path in self.model_checkpoints:
            model = self.model_class(self.config)
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                models.append(model)
            except Exception as e:
                logging.warning(f"Failed to load checkpoint {checkpoint_path}: {e}")
                
        return models
    
    def combine_predictions(self, predictions: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Temporal ensemble: average predictions + uncertainty estimation."""
        ensemble_predictions = {}
        if not predictions:
            return ensemble_predictions
            
        task_names = predictions[0].keys()
        
        for task in task_names:
            task_preds = []
            for pred_dict in predictions:
                if task in pred_dict and isinstance(pred_dict[task], torch.Tensor):
                    task_preds.append(pred_dict[task])
            
            if task_preds:
                # Stack predictions from all models
                stacked_preds = torch.stack(task_preds)  # (num_models, batch_size, ...)
                
                # Mean prediction
                ensemble_predictions[task] = stacked_preds.mean(dim=0)
                
                # Uncertainty estimation (standard deviation across models)
                ensemble_predictions[f'{task}_uncertainty'] = stacked_preds.std(dim=0)
        
        return ensemble_predictions


class BayesianModelAveraging(EnsembleMethod):
    """Bayesian Model Averaging with uncertainty weighting (IFinancialModel compatible)."""
    
    def __init__(self, models: List[IFinancialModel], validation_losses: List[float]):
        self.validation_losses = np.array(validation_losses)
        
        # Compute model weights based on validation performance
        # Convert losses to weights (lower loss = higher weight)
        inv_losses = 1.0 / (self.validation_losses + 1e-8)
        self.model_weights = inv_losses / inv_losses.sum()
        
        # Initialize parent with computed weights
        super().__init__(models, weights=self.model_weights.tolist())
        
    def combine_predictions(self, predictions: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """BMA: Weighted combination with epistemic uncertainty estimation."""
        ensemble_predictions = {}
        if not predictions:
            return ensemble_predictions
            
        task_names = predictions[0].keys()
        
        for task in task_names:
            weighted_preds = []
            
            for i, pred_dict in enumerate(predictions):
                if task in pred_dict and isinstance(pred_dict[task], torch.Tensor):
                    weighted_pred = pred_dict[task] * self.model_weights[i]
                    weighted_preds.append(weighted_pred)
            
            if weighted_preds:
                # Sum weighted predictions
                ensemble_predictions[task] = torch.stack(weighted_preds).sum(dim=0)
                
                # Compute epistemic uncertainty
                # Variance of predictions weighted by model confidence
                mean_pred = ensemble_predictions[task]
                epistemic_var = 0.0
                for i, pred_dict in enumerate(predictions):
                    if task in pred_dict:
                        diff = pred_dict[task] - mean_pred
                        epistemic_var += self.model_weights[i] * (diff ** 2)
                
                ensemble_predictions[f'{task}_epistemic_uncertainty'] = torch.sqrt(epistemic_var)
        
        return ensemble_predictions


class StackingEnsemble(EnsembleMethod):
    """Stacking ensemble with meta-learner (IFinancialModel compatible)."""
    
    def __init__(self, base_models: List[IFinancialModel], meta_learner_config: Dict[str, Any]):
        super().__init__(base_models)
        self.meta_learners = {}  # One meta-learner per task
        self.meta_learner_config = meta_learner_config
        self.is_fitted = False
        
    def _build_meta_learner(self, input_size: int, output_size: int, task: str) -> nn.Module:
        """Build meta-learner network."""
        hidden_size = self.meta_learner_config.get('hidden_size', 64)
        dropout = self.meta_learner_config.get('dropout', 0.1)
        
        if task == 'direction':
            # Classification meta-learner
            return nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, output_size)
            )
        else:
            # Regression meta-learner
            return nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, output_size)
            )
    
    def fit_meta_learners(self, x_val: torch.Tensor, y_val: Dict[str, torch.Tensor], 
                         epochs: int = 50):
        """Fit meta-learners using validation data."""
        
        # Get base model predictions
        base_predictions = self._get_base_predictions(x_val)
        
        # Train meta-learner for each task
        for task, targets in y_val.items():
            if task not in base_predictions:
                continue
                
            # Prepare meta-features (concatenated base model predictions)
            meta_features = torch.cat(base_predictions[task], dim=-1)
            input_size = meta_features.shape[-1]
            output_size = targets.shape[-1] if targets.dim() > 1 else 1
            
            # Build meta-learner
            meta_learner = self._build_meta_learner(input_size, output_size, task)
            optimizer = torch.optim.Adam(meta_learner.parameters(), lr=0.001)
            
            # Train meta-learner
            meta_learner.train()
            for epoch in range(epochs):
                optimizer.zero_grad()
                
                meta_pred = meta_learner(meta_features)
                
                if task == 'direction':
                    loss = F.cross_entropy(meta_pred, targets.long())
                else:
                    loss = F.mse_loss(meta_pred.squeeze(), targets.float())
                
                loss.backward()
                optimizer.step()
            
            self.meta_learners[task] = meta_learner
        
        self.is_fitted = True
    
    def _get_base_predictions(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """Get predictions from all base models."""
        base_predictions = {}
        
        for model in self.base_models:
            model.eval()
            with torch.no_grad():
                predictions = model(x)
                
                for task, pred in predictions.items():
                    if isinstance(pred, torch.Tensor):
                        if task not in base_predictions:
                            base_predictions[task] = []
                        base_predictions[task].append(pred)
        
        return base_predictions
    
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Stacking ensemble prediction."""
        if not self.is_fitted:
            raise ValueError("Meta-learners must be fitted before prediction")
        
        # Get base model predictions
        base_predictions = self._get_base_predictions(x)
        
        # Meta-learner predictions
        ensemble_predictions = {}
        
        for task, meta_learner in self.meta_learners.items():
            if task in base_predictions:
                # Prepare meta-features
                meta_features = torch.cat(base_predictions[task], dim=-1)
                
                # Get meta-learner prediction
                meta_learner.eval()
                with torch.no_grad():
                    ensemble_predictions[task] = meta_learner(meta_features)
        
        return ensemble_predictions


class Predictor:
    """Advanced prediction system with ensembling and calibration."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        app = _app()
        self.logger = app.make("logger", name=__name__)
        
        # Initialize components
        self.ensemble_method = None
        self.calibration = UncertaintyCalibration(config)
        self.confidence_threshold = config.get('ensemble', {}).get('confidence_threshold', 0.6)

        # Prediction filters
        self.regime_filters = config.get('ensemble', {}).get('regime_filters', {})
        self.technical_confirmations = config.get('ensemble', {}).get('use_technical_confirmations', True)
        
        # Device management (from UnifiedPredictor)
        self.device = self._get_device()
        
        # Data preprocessing components (from UnifiedPredictor)
        try:
            self.data_pipeline = app.make(IDataPipelineOrchestrator)
        except ImportError as e:
            self.logger.warning(f"Could not import data components: {e}")
            self.data_pipeline = None
            
        # Signal generation components (from UnifiedPredictor)
        try:
            from trading.signals import SignalGenerator
            from trading.risk import AdvancedRiskManager
            self.signal_generator = SignalGenerator(config)
            self.risk_manager = AdvancedRiskManager(config)
        except ImportError as e:
            self.logger.warning(f"Could not import trading components: {e}")
            self.signal_generator = None
            self.risk_manager = None
        
    def setup_ensemble(self, ensemble_type: str, models: List[IFinancialModel], 
                      **kwargs) -> None:
        """
        Setup ensemble method (IFinancialModel compatible).
        
        Args:
            ensemble_type: Type of ensemble ('weighted', 'temporal', 'bayesian', 'stacking')
            models: List of IFinancialModel instances to ensemble
            **kwargs: Additional arguments for specific ensemble types
        """
        if ensemble_type == 'weighted':
            weights = kwargs.get('weights', None)
            learnable = kwargs.get('learnable_weights', False)
            self.ensemble_method = WeightedEnsemble(models, weights, learnable)
            
        elif ensemble_type == 'temporal':
            checkpoints = kwargs.get('checkpoints', [])
            model_class = kwargs.get('model_class')
            self.ensemble_method = TemporalEnsemble(checkpoints, model_class, self.config)
            
        elif ensemble_type == 'bayesian':
            val_losses = kwargs.get('validation_losses', [])
            self.ensemble_method = BayesianModelAveraging(models, val_losses)
            
        elif ensemble_type == 'stacking':
            meta_config = kwargs.get('meta_learner_config', {'hidden_size': 64})
            self.ensemble_method = StackingEnsemble(models, meta_config)
            
        else:
            raise ValueError(f"Unknown ensemble type: {ensemble_type}")
    
    def fit_calibration(self, val_predictions: Dict[str, np.ndarray], 
                       val_targets: Dict[str, np.ndarray]) -> None:
        """Fit calibration on validation data."""
        
        for task in val_predictions:
            if task in val_targets:
                if task == 'direction':
                    # Fit temperature and Platt scaling for classification
                    self.calibration.fit_temperature_scaling(
                        val_predictions[task], val_targets[task].astype(int), task
                    )
                    # Convert logits to probabilities for Platt scaling
                    probs = F.softmax(torch.FloatTensor(val_predictions[task]), dim=-1).numpy()
                    self.calibration.fit_platt_scaling(probs, val_targets[task].astype(int), task)
                    
                else:
                    # Fit isotonic regression for continuous tasks
                    self.calibration.fit_isotonic_regression(
                        val_predictions[task], val_targets[task], task
                    )
    
    def predict(self, x: torch.Tensor, apply_filters: bool = True) -> Dict[str, Any]:
        """Advanced prediction with ensemble, calibration, and filtering."""
        
        if self.ensemble_method is None:
            raise ValueError("Ensemble method must be set before prediction")
        
        # Get ensemble predictions
        raw_predictions = self.ensemble_method.predict(x)
        
        # Convert to numpy for calibration
        numpy_predictions = {}
        for task, pred in raw_predictions.items():
            if isinstance(pred, torch.Tensor):
                numpy_predictions[task] = pred.cpu().numpy()
            else:
                numpy_predictions[task] = pred
        
        # Apply calibration
        calibrated_predictions = self.calibration.calibrate_predictions(numpy_predictions)
        
        # Compute confidence scores
        confidence_scores = self._compute_confidence_scores(calibrated_predictions)
        
        # Apply prediction filters if enabled
        if apply_filters:
            filtered_predictions = self._apply_prediction_filters(
                calibrated_predictions, confidence_scores, x
            )
        else:
            filtered_predictions = calibrated_predictions
        
        # Package results
        result = {
            'predictions': filtered_predictions,
            'confidence_scores': confidence_scores,
            'raw_predictions': numpy_predictions,
            'prediction_metadata': self._get_prediction_metadata(x)
        }
        
        return result
    
    def _compute_confidence_scores(self, predictions: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Compute confidence scores for predictions."""
        confidence_scores = {}
        
        # Direction confidence (entropy-based)
        if 'direction' in predictions:
            probs = predictions['direction']
            if probs.ndim > 1:
                # Multi-class case
                entropy_score = -np.sum(probs * np.log(probs + 1e-8), axis=1).mean()
                max_entropy = np.log(probs.shape[1])
                confidence_scores['direction'] = 1.0 - (entropy_score / max_entropy)
            else:
                # Binary case
                confidence_scores['direction'] = np.abs(probs - 0.5) * 2
        
        # OHLC confidence (prediction interval width)
        if 'ohlc' in predictions:
            if isinstance(predictions['ohlc'], np.ndarray) and predictions['ohlc'].ndim > 2:
                # Quantile predictions
                q_low = predictions['ohlc'][:, 0, :]  # Lowest quantile
                q_high = predictions['ohlc'][:, -1, :] # Highest quantile
                interval_width = np.mean(q_high - q_low)
                # Normalize confidence (smaller intervals = higher confidence)
                confidence_scores['ohlc'] = 1.0 / (1.0 + interval_width)
            else:
                confidence_scores['ohlc'] = 0.5  # Default confidence
        
        # Volatility confidence
        if 'volatility' in predictions:
            # Use coefficient of variation as confidence measure
            vol_mean = np.mean(predictions['volatility'])
            vol_std = np.std(predictions['volatility'])
            cv = vol_std / (vol_mean + 1e-8)
            confidence_scores['volatility'] = 1.0 / (1.0 + cv)
        
        return confidence_scores
    
    def _apply_prediction_filters(self, predictions: Dict[str, np.ndarray], 
                                confidence_scores: Dict[str, float], 
                                x: torch.Tensor) -> Dict[str, np.ndarray]:
        """Apply regime-based and technical analysis filters."""
        filtered_predictions = predictions.copy()
        
        # Confidence-based filtering
        for task, confidence in confidence_scores.items():
            if confidence < self.confidence_threshold:
                if task == 'direction':
                    # Set to neutral/uncertain prediction
                    if task in filtered_predictions:
                        neutral_prob = 1.0 / filtered_predictions[task].shape[-1]
                        filtered_predictions[task].fill(neutral_prob)
                elif task in filtered_predictions:
                    # Reduce prediction magnitude for low confidence
                    filtered_predictions[task] *= confidence
        
        # Technical confirmation filter
        if self.technical_confirmations and 'direction' in predictions:
            filtered_predictions = self._apply_technical_confirmations(
                filtered_predictions, x
            )
        
        return filtered_predictions
    
    def _apply_technical_confirmations(self, predictions: Dict[str, np.ndarray], 
                                     x: torch.Tensor) -> Dict[str, np.ndarray]:
        """Apply technical analysis confirmations."""
        # Extract recent price data from input
        # This is a simplified example - in practice, you'd use proper TA indicators
        
        if x.shape[1] < 20:  # Need sufficient history
            return predictions
        
        recent_prices = x[:, -20:, 3]  # Assuming close price is at index 3
        
        # Simple trend confirmation using moving averages
        sma_short = recent_prices[:, -5:].mean(dim=1)
        sma_long = recent_prices[:, -20:].mean(dim=1)
        
        trend_signal = (sma_short > sma_long).cpu().numpy().astype(float)
        
        # Adjust direction predictions based on trend
        if 'direction' in predictions:
            direction_probs = predictions['direction'].copy()
            
            for i in range(len(direction_probs)):
                if trend_signal[i] > 0.5:  # Uptrend
                    # Increase probability of up movement
                    if direction_probs.shape[1] >= 3:  # Assuming down/neutral/up
                        direction_probs[i, 2] *= 1.2  # Up
                        direction_probs[i, 0] *= 0.8  # Down
                else:  # Downtrend
                    # Increase probability of down movement
                    if direction_probs.shape[1] >= 3:
                        direction_probs[i, 0] *= 1.2  # Down
                        direction_probs[i, 2] *= 0.8  # Up
            
            # Renormalize probabilities
            direction_probs = direction_probs / direction_probs.sum(axis=1, keepdims=True)
            predictions['direction'] = direction_probs
        
        return predictions
    
    def _get_prediction_metadata(self, x: torch.Tensor) -> Dict[str, Any]:
        """Get metadata about the prediction context."""
        return {
            'input_shape': list(x.shape),
            'batch_size': x.shape[0],
            'sequence_length': x.shape[1],
            'feature_count': x.shape[2],
            'device': str(x.device)
        }
    
    def save_calibration(self, filepath: str) -> None:
        """Save calibration parameters."""
        calibration_data = {
            'temperature_scalers': self.calibration.temperature_scalers,
            'platt_scalers': self.calibration.platt_scalers,
            'isotonic_regressors': self.calibration.isotonic_regressors,
            'is_fitted': self.calibration.is_fitted
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(calibration_data, f)
    
    def load_calibration(self, filepath: str) -> None:
        """Load calibration parameters."""
        with open(filepath, 'rb') as f:
            calibration_data = pickle.load(f)
        
        self.calibration.temperature_scalers = calibration_data['temperature_scalers']
        self.calibration.platt_scalers = calibration_data['platt_scalers']  
        self.calibration.isotonic_regressors = calibration_data['isotonic_regressors']
        self.calibration.is_fitted = calibration_data['is_fitted']
    
    def _get_device(self) -> torch.device:
        """Get appropriate device for inference - Config-aware."""
        hardware_config = self.config.get('hardware', {})
        device_preference = hardware_config.get('device', 'auto')
        
        if device_preference == 'auto':
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device('mps')
            else:
                device = torch.device('cpu')
        else:
            device = torch.device(device_preference)
            
        self.logger.info(f"Using device: {device}")
        return device
    
    def preprocess_data(self, df: pd.DataFrame = None) -> torch.Tensor:
        """
        Preprocess input data for prediction using the same pipeline as training.
        Ensures feature dimensions match exactly with the trained model.
        """
        if self.data_pipeline is None:
            raise ValueError("Data pipeline not available. Check imports.")
            
        self.logger.info("Preprocessing input data...")
        
        # Use the complete data pipeline to ensure consistency with training
        try:
            # Get preprocessing artifacts from the correct locations
            scaler = getattr(self.data_pipeline, 'scaler', None)
            
            # The feature selector is under feature_engineer
            feature_selector = None
            selected_features = None
            if hasattr(self.data_pipeline, 'feature_engineer') and self.data_pipeline.feature_engineer:
                feature_selector = getattr(self.data_pipeline.feature_engineer, 'feature_selector', None)
            
            # Check if we have selected features from training
            if hasattr(self.data_pipeline, 'selected_features') and self.data_pipeline.selected_features:
                selected_features = self.data_pipeline.selected_features
                self.logger.info(f"Using pre-selected features: {len(selected_features)} features")
            
            # Get the last sequence for prediction
            sequence_length = self.config.get('data', {}).get('sequence_length', 128)
            
            if len(df) < sequence_length:
                raise ValueError(f"Need at least {sequence_length} rows for prediction, got {len(df)}")
            
            # Extract features following the same logic as training
            exclude_cols = set(self.config.get('data', {}).get('exclude_columns', []))
            all_feature_cols = [col for col in df.columns if col not in exclude_cols and col != 'date']
            
            # Use selected features if available, otherwise use all feature columns
            if selected_features:
                # Use the exact features that were selected during training
                feature_cols = [col for col in selected_features if col in df.columns]
                missing_features = set(selected_features) - set(df.columns)
                if missing_features:
                    self.logger.warning(f"Missing features: {missing_features}")
            else:
                feature_cols = all_feature_cols
            
            self.logger.info(f"Using {len(feature_cols)} features for prediction")
            
            # Get the feature data for the last sequence
            feature_data = df[feature_cols].iloc[-sequence_length:].values
            
            # Apply additional feature selection if feature_selector exists and no pre-selected features
            if feature_selector is not None and not selected_features:
                self.logger.info(f"Applying feature selection transform: {feature_data.shape[1]} features")
                # Reshape for feature selection (samples x features)
                reshaped_data = feature_data.reshape(-1, feature_data.shape[1])
                y = feature_data[:, -1]
                selected_feature_data, selected_feature_names = feature_selector.select_features(X=reshaped_data, y=y, feature_names=feature_cols)
                # Reshape back to sequence format
                feature_data = selected_feature_data.reshape(sequence_length, -1)
                self.logger.info(f"After feature selection: {feature_data.shape[1]} features")
            
            # Apply normalization if available and fitted
            if scaler is not None:
                try:
                    from sklearn.utils.validation import check_is_fitted
                    check_is_fitted(scaler)
                    self.logger.info("Applying feature normalization")
                    feature_data = scaler.transform(feature_data)
                except Exception as e:
                    self.logger.warning(f"Scaler not fitted or transform failed, skipping normalization: {e}")
            
            # Convert to tensor and add batch dimension
            X = torch.FloatTensor(feature_data).unsqueeze(0).to(self.device)
            
            self.logger.info(f"✓ Data preprocessed")
            
            return X
            
        except Exception as e:
            self.logger.error(f"Preprocessing failed: {e}")
            self.logger.error(traceback.format_exc())
            # exit(1)
            # Fallback: try to load preprocessing artifacts from model directory
            # return self._preprocess_with_fallback(df)
            raise e
    
    def predict_from_file(self, data_path: str, model_path: str = None) -> Dict[str, Any]:
        """
        Complete prediction pipeline from file - Config-aware.
        
        Args:
            data_path: Path to input data file
            model_path: Optional path to model file (if not already loaded)
            
        Returns:
            Complete prediction results
        """
        # Load model if path provided
        if model_path is not None:
            self.load_model(model_path)
            
        # Preprocess data
        X = self.preprocess_data(data_path=data_path)
        
        # Generate predictions
        results = self.predict(X, apply_filters=True)
        
        # Add metadata
        results.update({
            'data_path': data_path,
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device)
        })
        
        return results
    
    def predict_from_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Complete prediction pipeline from DataFrame - Config-aware.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            Complete prediction results
        """
        # Preprocess data
        X = self.preprocess_data(df=df)
        
        # Generate predictions
        results = self.predict(X, apply_filters=True)
        
        # Add metadata
        results.update({
            'data_source': 'dataframe',
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device)
        })
        
        return results
    
    def batch_predict(self, data_files: List[str]) -> List[Dict[str, Any]]:
        """
        Run predictions on multiple data files - Config-aware.
        
        Args:
            data_files: List of data file paths
            
        Returns:
            List of prediction results
        """
        results = []
        
        for data_file in data_files:
            self.logger.info(f"Processing {data_file}...")
            try:
                result = self.predict_from_file(data_file)
                result['data_file'] = data_file
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to process {data_file}: {e}")
                continue
        
        return results
    
    def load_model(self, model_path: str) -> None:
        """Load a single model for prediction - Config-aware."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # This is a simplified version - in practice you'd create the appropriate model
        # based on the model type detection from the path
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # For ensemble predictor, we assume models are already set up
        self.logger.info(f"✓ Model checkpoint loaded from {model_path}")
    
    def generate_trading_signals(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Generate trading signals from predictions - Config-aware."""
        if self.signal_generator is None:
            self.logger.warning("Signal generator not available")
            return self._generate_basic_signals(predictions)
            
        # Use the full signal generator
        try:
            signals = self.signal_generator.generate_signal(
                predictions=predictions,
                current_price=predictions.get('current_price', 2000.0),
                current_atr=predictions.get('current_atr', 0.01),
                timestamp=pd.Timestamp.now()
            )
            return signals
        except Exception as e:
            self.logger.error(f"Signal generation failed: {e}")
            return self._generate_basic_signals(predictions)
    
    def _generate_basic_signals(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Generate basic trading signals as fallback."""
        signals = {
            'action': 'HOLD',
            'confidence': 0.0,
            'entry_price': None,
            'stop_loss': None,
            'take_profit': None
        }
        
        if 'direction' in predictions:
            direction_info = predictions['direction']
            if isinstance(direction_info, dict):
                prediction = direction_info.get('prediction', 2)
                confidence = direction_info.get('confidence', 0.5)
            else:
                # Handle array format
                prediction = np.argmax(direction_info) if hasattr(direction_info, '__len__') else direction_info
                confidence = np.max(direction_info) if hasattr(direction_info, '__len__') else 0.5
            
            # Generate signals based on direction prediction
            confidence_threshold = self.config.get('ensemble', {}).get('confidence_threshold', 0.6)
            
            if confidence > confidence_threshold:
                if prediction == 1:  # Up
                    signals['action'] = 'BUY'
                elif prediction == 0:  # Down
                    signals['action'] = 'SELL'
                
                signals['confidence'] = float(confidence)
        
        return signals
