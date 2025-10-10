from ast import Dict
from analysis.visualization import ModelAnalyzer
from core import app
import sys
import os
from pathlib import Path

from data.orchestrator import DataPipelineOrchestrator
from models.factory import ModelFactory
from training.ensemble import Predictor
from training.training import TrainingManager
from utils.logging import MetricsLogger, PerformanceTracker, TrainingProgressTracker
from models.registry import register_all_models


# Configure optimal threading for multiprocessing compatibility
os.environ['NUMBA_THREADING_LAYER'] = 'workqueue'



project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data.interfaces import IDataPipelineOrchestrator
from core import app
import yaml
import time
from datetime import datetime
import psutil
import gc
import json
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class Trainer:
    """Complete optimized training pipeline with all advanced techniques."""
    
    def __init__(self):
        """Initialize the optimized training pipeline."""
        self.app = app
        self.config = self.app.config
        self.logger = self.app.make("logger", name=__name__)
        self.device = self._get_device()
        # Reproducibility (best-effort; AMP and CuDNN benchmark may introduce minor nondeterminism)
        try:
            import random
            import numpy as np
            import torch
            seed = int(self.config.get('training', {}).get('seed', 42))
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            # Optional strict determinism
            det = bool(self.config.get('training', {}).get('deterministic', False))
            if det:
                torch.use_deterministic_algorithms(True)
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            self.logger.info(f"🧪 Seeds set to {seed} (deterministic={det})")
        except Exception as _e:
            self.logger.warning(f"Failed to set full determinism: {_e}")

        # Create orchestrator via DI
        self.data_pipeline: DataPipelineOrchestrator = self.app.make(IDataPipelineOrchestrator)

        self.training_manager = TrainingManager(self.config)
        self.predictor = Predictor(self.config)
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        self.metrics_logger = MetricsLogger()
        
        # Training state
        self.models = {}
        self.best_models = {}
        self.training_history = {}
        # Collapse mitigation state
        self._collapse_streak = 0
        self._encoder_frozen = False
        self._last_mitigation_epoch = -1
        
        # Enable optimizations
        self._enable_training_optimizations()
    
    @staticmethod
    def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Remove _orig_mod. prefix from torch.compile() wrapped models."""
        return {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    
    def _enable_training_optimizations(self):
        """Enable PyTorch optimizations for faster training."""
        # Enable cuDNN benchmarking for consistent input sizes
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        
        # Enable memory efficient attention if available
        if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
            torch.backends.cuda.enable_flash_sdp(True)
        
        self.logger.info("✅ Training optimizations enabled")
    
    
    def prepare_data(self):
        """Prepare data with advanced feature engineering and caching."""
        self.logger.info("=== PHASE 1: DATA PREPARATION ===")
        self.performance_tracker.start_timer()
        
        # Load raw data with caching
        training_file = self.config['data'].get('training_file', 'data/raw/xauusd_15m.csv')
        self.logger.info(f"Loading raw data from {training_file}...")

        df = self.data_pipeline.load_and_preprocess_data(training_file)
        self.performance_tracker.end_timer('data_loading')
        
        # Basic feature engineering with caching
        self.logger.info("Applying basic feature engineering...")
        df = self.data_pipeline.engineer_features(df)
        self.performance_tracker.end_timer('features')
        
        # Create features and targets with consistent preprocessing
        from utils.preprocessing_utils import ConsistentPreprocessor
        consistent_preprocessor = ConsistentPreprocessor(self.config)
        
        self.logger.info("Creating sequences and targets...")
        X, y_direction, y_ohlc, y_volatility = consistent_preprocessor.preprocess_for_training(df, self.data_pipeline)
        
        # Time-based split (avoid data leakage)
        n_samples = len(X)
        train_split = self.config['data'].get('train_split', 0.7)
        val_split = self.config['data'].get('val_split', 0.2)
        
        n_train = int(n_samples * train_split)
        n_val = int(n_samples * val_split)
        
        # Split data
        X_train = X[:n_train]
        X_val = X[n_train:n_train + n_val]
        X_test = X[n_train + n_val:]
        
        y_dir_train = y_direction[:n_train]
        y_dir_val = y_direction[n_train:n_train + n_val]
        y_dir_test = y_direction[n_train + n_val:]
        
        y_ohlc_train = y_ohlc[:n_train]
        y_ohlc_val = y_ohlc[n_train:n_train + n_val]
        y_ohlc_test = y_ohlc[n_train + n_val:]
        
        y_vol_train = y_volatility[:n_train]
        y_vol_val = y_volatility[n_train:n_train + n_val]
        y_vol_test = y_volatility[n_train + n_val:]

        # Normalize features (fit on train only)
        self.logger.info("Normalizing features...")
        X_train_norm, X_val_norm, X_test_norm = self.data_pipeline.normalize_features(
            X_train, X_val, X_test
        )
        
        # Store processed data
        self.data = {
            'train': (X_train_norm, y_dir_train, y_ohlc_train, y_vol_train),
            'val': (X_val_norm, y_dir_val, y_ohlc_val, y_vol_val),
            'test': (X_test_norm, y_dir_test, y_ohlc_test, y_vol_test),
            'input_size': X_train_norm.shape[2],
            'forecast_horizon': self.config['data'].get('forecast_horizon')
        }
        
        self.logger.info(f"✅ Data preparation complete. Input size: {self.data['input_size']}")
        self.logger.info(f"📊 Training samples: {len(X_train_norm):,}")
        self.logger.info(f"📊 Validation samples: {len(X_val_norm):,}")
        self.logger.info(f"📊 Test samples: {len(X_test_norm):,}")
        self.performance_tracker.end_timer('data_preparation')
        
    def create_models(self):
        """Create all optimized models using ModelFactory with progress tracking."""
        self.logger.info("=== PHASE 2: MODEL CREATION VIA FACTORY PATTERN ===")
        
        input_size = self.data['input_size']
        forecast_horizon = self.data['forecast_horizon']
        
        # Register all available models
        register_all_models()
        available_models = ModelFactory.list_models()
        self.logger.info(f"📋 Available models in factory: {available_models}")
        
        # Get ensemble models from config
        ensemble_models = self.config['ensemble'].get('models', [])
        self.logger.info(f"📋 Ensemble models to create: {ensemble_models}")
        
        # Model name mappings (for backward compatibility)
        model_mapping = {
            'temporal_fusion_transformer': ('temporal_fusion_transformer', 'tft'),
            'multiscale_transformer': ('multiscale_transformer', 'mt'),
            'hierarchical_lstm': ('hierarchical_lstm', 'optimized_hlstm'),
            'chronos': ('chronos', 'chronos'),
        }
        
        # Create models via factory
        for model_key in ensemble_models:
            if model_key not in model_mapping:
                self.logger.warning(f"⚠️ Unknown model '{model_key}', skipping")
                continue
                
            factory_name, short_name = model_mapping[model_key]
            
            if factory_name not in available_models:
                self.logger.warning(f"⚠️ Model '{factory_name}' not registered in factory, skipping")
                continue
            
            self.logger.info(f"Creating {factory_name}...")
            try:
                # Create model via factory
                model = ModelFactory.create(
                    model_type=factory_name,
                    config=self.config,
                    input_size=input_size,
                    forecast_horizon=forecast_horizon
                ).to(self.device)
                
                # Store with short name for backward compatibility
                self.models[short_name] = model
                
                # Get model info
                model_info = model.get_model_info()
                self.logger.info(f"✅ {factory_name} created: {model_info['num_parameters']:,} parameters")
                
            except Exception as e:
                self.logger.error(f"❌ Failed to create {factory_name}: {e}")
                import traceback
                self.logger.error(traceback.format_exc())
                self.logger.warning(f"Continuing without {factory_name} model")

        # Print model summary
        self.logger.info(f"\n{'='*60}")
        self.logger.info("🤖 MODELS CREATED SUMMARY")
        self.logger.info(f"{'='*60}")
        total_params = 0
        for name, model in self.models.items():
            if hasattr(model, 'get_num_parameters'):
                num_params = model.get_num_parameters()
            else:
                num_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params += num_params
            self.logger.info(f"📊 {name}: {num_params:,} total params, {trainable_params:,} trainable")
        
        self.logger.info(f"📊 Total Parameters: {total_params:,}")
        self.logger.info(f"{'='*60}")

    def train_individual_model(self, model_name: str, model: nn.Module) -> Dict[str, float]:
        """Train an individual model with advanced techniques and progress tracking."""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"🚀 TRAINING {model_name.upper()}")
        self.logger.info(f"{'='*80}")
        
        cpu_workers = self.config.get('training', {}).get('cpu_workers', 4)
        prefetch_factor = self.config.get('training', {}).get('prefetch_factor', 2)
        # Reduce workers on low-shm environments to avoid bus error
        num_workers = 0  # use main process dataloading for stability in CI

        # Get model-specific config
        model_config = model.get_model_config()
        batch_size = model_config.get('batch_size', 64)
        epochs = model_config.get('epochs', 60)
        # Cap epochs for iterative testing if configured
        max_test_epochs = self.config.get('training', {}).get('max_test_epochs', None)
        if max_test_epochs is not None:
            try:
                epochs = min(epochs, int(max_test_epochs))
                self.logger.info(f"🧪 Capping epochs to {epochs} for test run (max_test_epochs)")
            except Exception:
                pass
        
        # Compile model with torch.compile if available (PyTorch 2.0+)
        # ✅ FIXED: TFT compilation now works (removed excessive clones)
        model = self.compile_model(model, model_name)
        
        # Flash Attention status
        self.check_flash_attention()
        
        # Initialize progress tracker
        progress_tracker = TrainingProgressTracker(epochs, self.logger)
        
        # Create data loaders with optimizations
        X_train, y_dir_train, y_ohlc_train, y_vol_train = self.data['train']
        X_val, y_dir_val, y_ohlc_val, y_vol_val = self.data['val']
        
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_dir_train),
            torch.FloatTensor(y_ohlc_train),
            torch.FloatTensor(y_vol_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.LongTensor(y_dir_val),
            torch.FloatTensor(y_ohlc_val),
            torch.FloatTensor(y_vol_val)
        )
        
        
        # When num_workers=0, prefetch_factor must be None
        pf = None if num_workers == 0 else prefetch_factor
        train_loader, val_loader = self.create_dataloaders(train_dataset, val_dataset, y_dir_train, batch_size, num_workers, pf)
        
        # Setup optimizer and scheduler
        # For OneCycleLR, we need to know steps_per_epoch
        steps_per_epoch = len(train_loader)
        optimizer, scheduler = self.training_manager.setup_optimizer_and_scheduler(
            model, epochs, steps_per_epoch=steps_per_epoch
        )
        
        # Setup enhanced loss function with class balancing
        from training.loss import create_loss_function
        criterion = create_loss_function(self.config, model_config)
        # Set BalancedSoftmax priors or CB-Focal weights from full train set once
        try:
            if hasattr(criterion, 'direction_loss_fn'):
                y_dir_np = y_dir_train if not isinstance(y_dir_train, torch.Tensor) else y_dir_train
                if hasattr(criterion.direction_loss_fn, 'update_class_priors'):
                    criterion.direction_loss_fn.update_class_priors(y_dir_np)
                    self.logger.info("📊 BalancedSoftmax priors set from full training set (pre-training)")
                if hasattr(criterion.direction_loss_fn, 'update_class_weights'):
                    criterion.direction_loss_fn.update_class_weights(y_dir_np)
                    self.logger.info("📊 CB-Focal class weights set from full training set (pre-training)")
        except Exception as e:
            self.logger.warning(f"⚠️ Failed initializing class priors/weights: {e}")

        # If using Balanced Softmax, set priors from the full training set before training
        try:
            if hasattr(criterion, 'direction_loss_fn') and \
               hasattr(criterion.direction_loss_fn, 'update_class_priors'):
                bsx_mode = self.config.get('training', {}).get('balanced_softmax_update_mode', 'dataset')
                if bsx_mode == 'dataset':
                    y_dir_np = y_dir_train if not isinstance(y_dir_train, torch.Tensor) else y_dir_train.cpu().numpy()
                    criterion.direction_loss_fn.update_class_priors(y_dir_np)
                    self.logger.info("📊 BalancedSoftmax priors set from full training set")
        except Exception as e:
            self.logger.warning(f"⚠️ Failed setting BalancedSoftmax priors: {e}")
        
        # Setup Enhanced EarlyStopping with collapse detection
        early_stopping = self.training_manager.setup_early_stopping()
        
        # Setup training monitor
        from utils.training_utils import TrainingMonitor
        training_monitor = TrainingMonitor(self.config)
        
        # Mixed precision training if enabled and GPU supports it (Volta+ / Compute Capability >= 7.0)
        config_amp = self.config.get('training', {}).get('use_mixed_precision', True)
        use_amp = config_amp and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        if use_amp:
            self.logger.info("✅ Mixed Precision (AMP) enabled - FP16 training")
        else:
            self.logger.info("⚠️  Mixed Precision disabled (FP32 training)")
        
        # Training loop with advanced techniques
        best_val_loss = float('inf')
        best_dir_acc = -1.0
        best_by_acc_state = None
        training_history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        
        # Check if OneCycleLR (needs per-batch stepping)
        is_onecycle = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
        
        # Optional head-only warmup to shape decision boundaries before full fine-tuning
        head_warmup_epochs = int(self.config.get('training', {}).get('head_warmup_epochs', 0))
        base_lr = model_config.get('learning_rate', 0.001)
        for epoch in range(epochs):
            # Apply head-only warmup freeze/unfreeze
            if head_warmup_epochs and epoch < head_warmup_epochs:
                self._toggle_encoder_freeze(model, freeze=True)
                # Boost head LR relative to default head factor (which is 0.3 of base); scale up 3x -> ~ base
                try:
                    for pg in optimizer.param_groups:
                        # Heuristic: raise very low LRs (<= base_lr*0.35) towards base_lr
                        if pg.get('lr', 0.0) <= base_lr * 0.35:
                            pg['lr'] = max(base_lr, pg['lr'] * 3.5)
                except Exception:
                    pass
                self.logger.info(f"🧪 Head warmup active (epoch {epoch+1}/{head_warmup_epochs}) - encoder frozen, head LR boosted")
            elif head_warmup_epochs and epoch == head_warmup_epochs:
                # End warmup: unfreeze all for joint training, restore LR schedule automatically via scheduler
                self._toggle_encoder_freeze(model, freeze=False)
                self.logger.info("🧪 Head warmup finished - encoder unfrozen for joint training")
            # Training epoch with mixed precision
            model.train()
            train_metrics = self._train_epoch_optimized(
                model, train_loader, optimizer, criterion, epoch, use_amp, scaler, 
                scheduler if is_onecycle else None  # Pass scheduler for per-batch stepping
            )
            
            # Validation epoch
            model.eval()
            val_metrics = self._validate_epoch_optimized(
                model, val_loader, criterion, use_amp
            )
            
            # Update scheduler (per-epoch schedulers only)
            if not is_onecycle:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics['loss'])
                else:
                    scheduler.step()
                
            # Update training state
            training_state = self.training_manager.update_training_state(
                epoch, epochs, train_metrics['loss']
            )
            
            # Update progress tracker
            progress_tracker.update_epoch(
                epoch, train_metrics, val_metrics, training_state, model_name
            )
            
            # Enhanced monitoring with classification metrics
            predictions_tensor = val_metrics.get('predictions', {}).get('direction')
            targets_tensor = val_metrics.get('targets')
            
            if predictions_tensor is not None and targets_tensor is not None:
                training_monitor.log_epoch_metrics(
                    epoch=epoch,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                    predictions=predictions_tensor,
                    targets=targets_tensor
                )
            
            # Save best model (by loss)
            current_val_loss = val_metrics['loss']
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                # Strip _orig_mod. prefix from compiled models
                state_dict = model.state_dict()
                clean_state_dict = self._clean_state_dict(state_dict)
                clean_state_dict = {k: v.cpu().clone().detach() for k, v in clean_state_dict.items()}
                self.best_models[model_name] = {
                    'model_state': clean_state_dict,
                    'epoch': epoch,
                    'val_loss': best_val_loss,
                    'metrics': {k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v for k, v in val_metrics.items() if k not in ['predictions', 'targets']}
                }
                self.logger.info(f"💾 NEW BEST MODEL! Val Loss: {best_val_loss:.4f}")

            # Track best by direction accuracy
            current_dir_acc = val_metrics.get('direction_accuracy', 0.0)
            if current_dir_acc > best_dir_acc:
                best_dir_acc = current_dir_acc
                state_dict = model.state_dict()
                clean_state_dict = self._clean_state_dict(state_dict)
                clean_state_dict = {k: v.cpu().clone().detach() for k, v in clean_state_dict.items()}
                best_by_acc_state = {
                    'model_state': clean_state_dict,
                    'epoch': epoch,
                    'val_dir_acc': best_dir_acc,
                    'metrics': {k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v for k, v in val_metrics.items() if k not in ['predictions', 'targets']}
                }
                self.logger.info(f"💾 NEW BEST (Accuracy)! Dir Acc: {best_dir_acc:.4f}")
            
            # Store history
            training_history['train_loss'].append(train_metrics['loss'])
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['metrics'].append(val_metrics)
            
            # Check enhanced early stopping with collapse detection
            if early_stopping is not None:
                should_stop = early_stopping(
                    metrics=val_metrics, 
                    predictions=predictions_tensor,
                    epoch=epoch
                )
                if should_stop:
                    summary = early_stopping.get_summary()
                    self.logger.info(f"⏹️  Early stopping triggered at epoch {epoch+1}/{epochs}")
                    self.logger.info(f"   Best epoch was {summary['best_epoch']+1} with score {summary['best_score']:.4f}")
                    if summary['epochs_with_collapse'] > 0:
                        self.logger.warning(f"   Stopped due to class collapse ({summary['epochs_with_collapse']} epochs)")
                    break

            # Apply anti-collapse mitigations based on validation diagnostics
            self._apply_collapse_mitigations(model, optimizer, criterion, val_metrics, epoch)
            
            # Memory cleanup
            if epoch % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Finalize training (SWA if applicable)
        swa_model = self.training_manager.finalize_training(train_loader)
        if swa_model:
            self.logger.info("🔄 Applied Stochastic Weight Averaging")
            # Evaluate SWA model and use if better
            swa_val_loss = self._evaluate_model(swa_model, val_loader, criterion)
            if swa_val_loss < best_val_loss:
                self.best_models[model_name]['model_state'] = {k: v.cpu().clone().detach() for k, v in swa_model.state_dict().items()}
                self.best_models[model_name]['val_loss'] = swa_val_loss
                self.logger.info("✅ SWA model selected as best")
        
        self.training_history[model_name] = training_history

        # Persist best-by-accuracy checkpoint alongside loss-based one
        if best_by_acc_state is not None:
            self.best_models[f"{model_name}_best_acc"] = best_by_acc_state
        
        # Training summary
        summary = progress_tracker.get_training_summary()
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"✅ TRAINING {model_name.upper()} COMPLETED")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"⏱️  Total Time: {summary['total_time']:.2f}s")
        self.logger.info(f"📊 Best Val Loss: {best_val_loss:.4f}")
        self.logger.info(f"🔄 Avg Epoch Time: {summary['avg_epoch_time']:.2f}s")
        self.logger.info(f"{'='*60}")
        
        return {'best_val_loss': best_val_loss, 'training_time': summary['total_time']}

    def _apply_collapse_mitigations(self, model: nn.Module, optimizer: optim.Optimizer, criterion: nn.Module, val_metrics: Dict[str, Any], epoch: int) -> None:
        """Detect and mitigate direction class collapse adaptively."""
        dominant_ratio = float(val_metrics.get('dominant_class_ratio', 0.0))
        entropy = float(val_metrics.get('prediction_entropy', 0.0))
        collapsed = bool(val_metrics.get('collapsed', False)) or (dominant_ratio >= 0.90)
        entropy_too_low = entropy < 0.9  # heuristic; normalized entropy reported separately

        if collapsed or entropy_too_low:
            self._collapse_streak += 1
        else:
            # Reset streak and unfreeze if previously frozen
            self._collapse_streak = 0
            if self._encoder_frozen:
                self._toggle_encoder_freeze(model, freeze=False)
                self._encoder_frozen = False
                self.logger.info("🧊 Unfroze encoder after collapse resolved")

        if self._collapse_streak >= 1 and (epoch - self._last_mitigation_epoch) >= 0:
            self._last_mitigation_epoch = epoch
            self.logger.warning(f"🛡️  Collapse mitigation triggered (streak={self._collapse_streak}, ratio={dominant_ratio:.2f}, entropy={entropy:.3f})")

            # 1) Lower LR to prevent overconfident minima
            for pg in optimizer.param_groups:
                old_lr = pg.get('lr', 0.0)
                pg['lr'] = max(old_lr * 0.5, 1e-6)
            self.logger.info("↘️  Reduced learning rate by 50% for all param groups")

            # 2) Increase direction loss weight to emphasize classification
            if hasattr(criterion, 'weights') and 'direction' in getattr(criterion, 'weights', {}):
                new_w = float(criterion.weights['direction']) * 1.25
                criterion.weights['direction'] = new_w
                self.logger.info(f"⚖️  Increased direction loss weight -> {new_w:.3f}")

            # 3) Switch to class-balanced focal loss if not already
            try:
                from training.loss import ClassBalancedFocalLoss
                if hasattr(criterion, 'direction_loss_fn') and not isinstance(criterion.direction_loss_fn, ClassBalancedFocalLoss):
                    criterion.direction_loss_fn = ClassBalancedFocalLoss(self.config,
                                                                         beta=self.config.get('training', {}).get('cb_beta', 0.9999),
                                                                         gamma=self.config.get('training', {}).get('cb_gamma', 2.0))
                    self.logger.info("🔁 Switched direction loss to Class-Balanced Focal Loss")
            except Exception:
                pass

            # 3b) Strengthen regularizers (entropy/distribution) immediately
            try:
                if hasattr(criterion, 'use_distribution_matching'):
                    criterion.use_distribution_matching = True
                    # Increase weights cautiously
                    if hasattr(criterion, 'distribution_matching_weight'):
                        criterion.distribution_matching_weight = max(0.5, float(getattr(criterion, 'distribution_matching_weight', 0.5)))
                if hasattr(criterion, 'use_entropy_reg') and hasattr(criterion, 'entropy_weight'):
                    criterion.use_entropy_reg = True
                    criterion.entropy_weight = max(0.2, float(getattr(criterion, 'entropy_weight', 0.1)))
                # Temporarily increase temperature to soften predictions
                if hasattr(criterion, 'current_logit_temperature'):
                    criterion.current_logit_temperature = max(1.5, float(getattr(criterion, 'current_logit_temperature', 1.0)))
            except Exception:
                pass

            # 4) Freeze encoder; train head-only for a few epochs
            if not self._encoder_frozen:
                self._toggle_encoder_freeze(model, freeze=True)
                self._encoder_frozen = True
                self.logger.info("🧊 Froze encoder to refine decision head")

    def _toggle_encoder_freeze(self, model: nn.Module, freeze: bool = True) -> None:
        """Freeze or unfreeze all parameters except direction head."""
        freeze_names = []
        for name, param in model.named_parameters():
            is_direction_head = ('prediction_heads.direction' in name) or name.startswith('prediction_heads.direction')
            if is_direction_head:
                param.requires_grad = True
                continue
            param.requires_grad = not freeze if ('prediction_heads' in name) else (not freeze)
            if freeze:
                freeze_names.append(name)
        if freeze:
            self.logger.debug(f"Frozen params (sample): {freeze_names[:5]} ... total {len(freeze_names)}")
    
    def create_dataloaders(self, train_dataset, val_dataset, y_dir_train, batch_size, num_workers, prefetch_factor):

        # Check if balanced sampling is enabled
        use_balanced_sampling = self.config.get('training', {}).get('use_balanced_sampling', True)
        sampler_type = self.config.get('training', {}).get('sampler_type', 'balanced')

        self.logger.info(f"📦 DataLoader: {num_workers} workers, prefetch_factor={prefetch_factor}")
        self.logger.info(f"📊 Balanced sampling: {use_balanced_sampling}, type: {sampler_type}")
        
        if use_balanced_sampling:
            from utils.sampling_utils import create_balanced_dataloader
            # Create balanced train loader
            train_loader = create_balanced_dataloader(
                dataset=train_dataset,
                targets=y_dir_train,
                config=self.config,
                batch_size=batch_size,
                sampler_type=sampler_type,
                num_workers=num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
                prefetch_factor=prefetch_factor,
                persistent_workers=True
            )
            
            # Validation loader (no balancing needed)
            # Build kwargs conditionally for num_workers
            val_kwargs = {
                'batch_size': batch_size,
                'shuffle': False,
                'num_workers': num_workers
            }
            if num_workers > 0:
                val_kwargs.update({
                    'pin_memory': True if torch.cuda.is_available() else False,
                    'prefetch_factor': 4,
                    'persistent_workers': True
                })
            val_loader = DataLoader(
                val_dataset,
                **val_kwargs
            )
        else:
            # Standard data loaders
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=False,  # FIXED: Never shuffle time series data
                num_workers=num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
                prefetch_factor=prefetch_factor,
                persistent_workers=True
            )
            val_kwargs = {
                'batch_size': batch_size,
                'shuffle': False,
                'num_workers': num_workers
            }
            if num_workers > 0:
                val_kwargs.update({
                    'pin_memory': True if torch.cuda.is_available() else False,
                    'prefetch_factor': 4,
                    'persistent_workers': True
                })
            val_loader = DataLoader(
                val_dataset,
                **val_kwargs
            )

        return train_loader, val_loader
    
    def compile_model(self, model, model_name):
        use_compile = self.config.get('training', {}).get('use_model_compilation', False)
        
        # ✅ FIX: Skip compilation for models with quantile operations or dynamic dimensions
        skip_compile_models = [
            # 'optimized_hlstm',  # Has dynamic stride issues in multi-scale pooling
            # 'multiscale_transformer'  # Has quantile operations
        ]
        
        if use_compile and hasattr(torch, 'compile') and model_name not in skip_compile_models:
            try:
                # ✅ FIX: Use more conservative compilation mode to avoid CUDA Graphs issues
                model = torch.compile(model, mode='default', fullgraph=False, dynamic=True)
                self.logger.info(f"✅ Model {model_name} compiled with torch.compile (default mode, dynamic=True)")
            except Exception as e:
                self.logger.warning(f"⚠️  Model {model_name} compilation failed: {e}, using uncompiled model")
        else:
            if model_name in skip_compile_models:
                self.logger.info(f"⚠️  Model {model_name} compilation skipped (quantile operations)")
            else:
                self.logger.info(f"⚠️  Model {model_name} compilation disabled or torch.compile not available")
        
        return model

    def check_flash_attention(self):
        use_flash = self.config.get('training', {}).get('use_flash_attention', True)
        has_flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if use_flash and has_flash and torch.cuda.is_available():
            self.logger.info("⚡ Flash Attention enabled (PyTorch SDPA backend)")
        elif use_flash and has_flash:
            self.logger.info("⚡ Flash Attention available but GPU not detected")
        elif use_flash:
            self.logger.info("⚠️  Flash Attention requested but PyTorch 2.0+ required")
        else:
            self.logger.info("ℹ️  Flash Attention disabled in config")

    def _train_epoch_optimized(self, model, train_loader, optimizer, criterion, epoch, use_amp, scaler, scheduler=None):
        """Optimized training epoch with mixed precision and gradient accumulation."""
        total_loss = 0.0
        num_batches = 0
        
        # Get gradient accumulation steps
        accumulation_steps = self.config['training'].get('gradient_accumulation_steps', 1)
        gradient_clip_norm = self.config['training'].get('gradient_clip_norm', 1.0)
        
        # Progress bar for batches
        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}", leave=False)
        
        for batch_idx, (X, y_direction, y_ohlc, y_volatility) in enumerate(pbar):
            X = X.to(self.device, non_blocking=True)
            y_direction = y_direction.to(self.device, non_blocking=True)
            y_ohlc = y_ohlc.to(self.device, non_blocking=True)
            y_volatility = y_volatility.to(self.device, non_blocking=True)
            
            # Apply curriculum learning and data augmentation
            X, y_direction, y_ohlc, y_volatility = self.training_manager.prepare_batch(
                X, y_direction, y_ohlc, y_volatility, epoch, training=True
            )
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                # Mark CUDA graph step boundary to prevent tensor overwriting
                if hasattr(torch.compiler, 'is_compiling') and torch.compiler.is_compiling():
                    torch.compiler.cudagraph_mark_step_begin()
                
                predictions = model(X)
                
                # Update epoch for adaptive loss behavior
                if hasattr(criterion, 'update_epoch'):
                    criterion.update_epoch(epoch)
                
                # Compute loss (returns dict with component losses)
                loss_dict = criterion(predictions, y_direction, y_ohlc, y_volatility)
                loss = loss_dict['total']
                
                # Scale loss for gradient accumulation
                loss = loss / accumulation_steps
            
            # Backward pass with AMP
            scaler.scale(loss).backward()
            
            # Update weights every accumulation_steps batches
            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                # Gradient clipping (unscale first for accurate clipping)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                
                # Optimizer step
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
                
                # Step OneCycleLR if provided (per-batch stepping)
                if scheduler is not None:
                    scheduler.step()
            
            total_loss += loss.item() * accumulation_steps  # Unscale for logging
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'Loss': f"{loss.item() * accumulation_steps:.4f}"})
        
        return {'loss': total_loss / num_batches}
    
    def _validate_epoch_optimized(self, model, val_loader, criterion, use_amp=False):
        """Optimized validation epoch with mixed precision."""
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        # DIAGNOSTIC: Track predictions per class
        all_predictions = []
        all_targets = []
        all_direction_logits = []
        
        with torch.no_grad():
            for X, y_direction, y_ohlc, y_volatility in val_loader:
                X = X.to(self.device, non_blocking=True)
                y_direction = y_direction.to(self.device, non_blocking=True)
                y_ohlc = y_ohlc.to(self.device, non_blocking=True)
                y_volatility = y_volatility.to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                    predictions = model(X)
                    loss_dict = criterion(predictions, y_direction, y_ohlc, y_volatility)
                    loss = loss_dict['total']
                
                # Calculate accuracy
                if 'direction' in predictions:
                    direction_logits = predictions['direction']
                    pred_direction = torch.argmax(direction_logits, dim=1)
                    correct = (pred_direction == y_direction).sum().item()
                    total_correct += correct
                    total_samples += len(y_direction)
                    
                    # DIAGNOSTIC: Collect all predictions and targets
                    all_predictions.extend(pred_direction.cpu().numpy().tolist())
                    all_targets.extend(y_direction.cpu().numpy().tolist())
                    all_direction_logits.append(direction_logits.cpu())
                
                total_loss += loss.item()
        
        # Combine all direction logits for monitoring
        val_predictions = {}
        if all_direction_logits:
            val_predictions['direction'] = torch.cat(all_direction_logits, dim=0)
        
        # DIAGNOSTIC: Log class distribution and detect collapse
        if all_predictions:
            from utils.target_utils import get_num_classes_for_scheme, detect_class_collapse, get_class_names_for_scheme
            
            direction_scheme = self.config['data'].get('direction_classification', 'multi_class')
            num_classes = get_num_classes_for_scheme(direction_scheme)
            
            pred_counts = np.bincount(all_predictions, minlength=num_classes)
            target_counts = np.bincount(all_targets, minlength=num_classes)
            
            class_names = get_class_names_for_scheme(direction_scheme)
            
            # Log distribution
            pred_str = ", ".join([f"{name}={count}" for name, count in zip(class_names, pred_counts)])
            target_str = ", ".join([f"{name}={count}" for name, count in zip(class_names, target_counts)])
            
            self.logger.info(f"   📊 Predictions: {pred_str}")
            self.logger.info(f"   📊 Targets:     {target_str}")
            
            # Detect collapse
            collapse_info = detect_class_collapse(np.array(all_predictions), threshold=0.90)

            if collapse_info['collapsed']:
                self.logger.warning(
                    f"   ⚠️  CLASS COLLAPSE DETECTED! Dominant class {collapse_info['dominant_class']} "
                    f"has {collapse_info['dominant_ratio']:.1%} of predictions (entropy: {collapse_info['entropy']:.3f})"
                )
        
        avg_loss = total_loss / len(val_loader)
        # Compute balanced metrics if we have predictions and targets
        balanced_accuracy = None
        macro_f1 = None
        macro_precision = None
        macro_recall = None
        mcc = None
        if all_predictions and all_targets:
            from utils.target_utils import ClassificationMetrics
            cm = ClassificationMetrics().compute_metrics(
                np.array(all_targets), np.array(all_predictions),
                self.config['data'].get('direction_classification', 'multi_class')
            )
            balanced_accuracy = cm.get('balanced_accuracy', 0.0)
            macro_f1 = cm.get('macro_f1', 0.0)
            macro_precision = cm.get('macro_precision', 0.0)
            macro_recall = cm.get('macro_recall', 0.0)
            mcc = cm.get('matthews_corrcoef', 0.0)
            # Optionally attach confusion matrix for logging consumers
            cmatrix = cm.get('confusion_matrix')
        else:
            cmatrix = None

        # Compute predicted class ratios and entropy if available
        if all_predictions:
            num_classes = len(pred_counts)
            probs = pred_counts / max(sum(pred_counts), 1)
            pred_entropy = -np.sum(probs * np.log(probs + 1e-12))
            dominant_ratio = float(probs.max())
            collapsed_flag = dominant_ratio >= 0.90
        else:
            pred_entropy = 0.0
            dominant_ratio = 0.0
            collapsed_flag = False

        metrics = {
            'loss': avg_loss,
            'val_loss': avg_loss,  # Duplicate for early stopping compatibility
            'direction_accuracy': total_correct / total_samples if total_samples > 0 else 0.0,
            'balanced_accuracy': balanced_accuracy if balanced_accuracy is not None else 0.0,
            'macro_f1': macro_f1 if macro_f1 is not None else 0.0,
            'macro_precision': macro_precision if macro_precision is not None else 0.0,
            'macro_recall': macro_recall if macro_recall is not None else 0.0,
            'matthews_corrcoef': mcc if mcc is not None else 0.0,
            'confusion_matrix': cmatrix,
            'prediction_entropy': float(pred_entropy),
            'dominant_class_ratio': float(dominant_ratio),
            'collapsed': bool(collapsed_flag),
            'predictions': val_predictions,
            'targets': torch.tensor(all_targets) if all_targets else None
        }
        
        return metrics
    
    def _evaluate_model(self, model, data_loader, criterion):
        """Evaluate model and return loss."""
        model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for X, y_direction, y_ohlc, y_volatility in data_loader:
                X = X.to(self.device)
                y_direction = y_direction.to(self.device)
                y_ohlc = y_ohlc.to(self.device)
                y_volatility = y_volatility.to(self.device)
                
                predictions = model(X)
                loss_out = criterion(predictions, y_direction, y_ohlc, y_volatility)
                # Support both dict outputs (with component losses) and tensor outputs
                if isinstance(loss_out, dict):
                    loss_tensor = loss_out.get('total', None)
                    if loss_tensor is not None and hasattr(loss_tensor, 'item'):
                        total_loss += float(loss_tensor.item())
                    elif loss_tensor is not None and isinstance(loss_tensor, (int, float)):
                        total_loss += float(loss_tensor)
                    else:
                        # Fallback: sum numeric/tensor components
                        comp_sum = 0.0
                        for v in loss_out.values():
                            if hasattr(v, 'item'):
                                comp_sum += float(v.item())
                            elif isinstance(v, (int, float)):
                                comp_sum += float(v)
                        total_loss += comp_sum
                else:
                    # Assume tensor/float
                    total_loss += float(loss_out.item() if hasattr(loss_out, 'item') else loss_out)
        
        return total_loss / len(data_loader)
    
    def setup_ensemble(self):
        """Setup ensemble with best trained models."""
        self.logger.info("=== PHASE 3: ENSEMBLE SETUP ===")
        
        if not self.best_models:
            self.logger.error("❌ No trained models available for ensemble")
            return
        
        # Load best model states
        ensemble_models = []
        validation_losses = []
        
        for model_name, best_info in self.best_models.items():
            if model_name in self.models:
                # Load best state (already cleaned from _orig_mod. prefix)
                self.models[model_name].load_state_dict(best_info['model_state'], strict=True)
                ensemble_models.append(self.models[model_name])
                validation_losses.append(best_info['val_loss'])
                
                self.logger.info(
                    f"✅ Added {model_name} to ensemble (val_loss: {best_info['val_loss']:.4f})"
                )
        
        # Setup Bayesian Model Averaging (recommended)
        self.predictor.setup_ensemble(
            self.config['ensemble'].get('method', 'bayesian'), 
            ensemble_models, 
            validation_losses=validation_losses
        )
        
        # Fit calibration
        self._fit_calibration()
        
        self.logger.info("✅ Ensemble setup completed with Bayesian Model Averaging")
    
    def _fit_calibration(self):
        """Fit calibration on validation data."""
        self.logger.info("🔄 Fitting uncertainty calibration...")
        # Allow disabling calibration via configuration (use_calibration: false)
        if not self.config.get('ensemble', {}).get('use_calibration', True):
            self.logger.info("⚙️  Calibration disabled in config; skipping calibration step")
            return
        
        X_val, y_dir_val, y_ohlc_val, y_vol_val = self.data['val']
        
        # Get validation predictions
        val_predictions = {}
        val_targets = {
            'direction': y_dir_val,
            'ohlc': y_ohlc_val,
            'volatility': y_vol_val
        }
        
        # Collect predictions from ensemble in batches to reduce VRAM pressure
        batch_size = int(self.config.get('evaluation', {}).get('calibration_batch_size', 512))
        preds_accum = {}
        with torch.no_grad():
            if self.predictor.ensemble_method is not None:
                n = len(X_val)
                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    X_batch = torch.FloatTensor(X_val[start:end]).to(self.device)
                    batch_pred = self.predictor.ensemble_method.predict(X_batch)
                    for task, pred in batch_pred.items():
                        if isinstance(pred, torch.Tensor):
                            preds_accum.setdefault(task, []).append(pred.cpu())
                # Concatenate accumulated predictions
                for task, chunks in preds_accum.items():
                    val_predictions[task] = torch.cat(chunks, dim=0).numpy()
        
        # Fit calibration
        if val_predictions:
            self.predictor.fit_calibration(val_predictions, val_targets)
            self.logger.info("✅ Calibration fitted successfully")
        else:
            self.logger.warning("⚠️ No predictions available for calibration")
    
    def evaluate_system(self):
        """Comprehensive evaluation of the optimized system."""
        self.logger.info("=== PHASE 4: SYSTEM EVALUATION ===")
        
        X_test, y_dir_test, y_ohlc_test, y_vol_test = self.data['test']
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        
        # Get ensemble predictions
        results = self.predictor.predict(X_test_tensor, apply_filters=True)
        predictions = results['predictions']
        confidence_scores = results['confidence_scores']
        
        # Evaluate predictions
        analyzer = ModelAnalyzer(self.config)
        
        # Prepare targets
        targets = {
            'direction': y_dir_test,
            'ohlc': y_ohlc_test,
            'volatility': y_vol_test
        }
        
        # Analyze performance
        analysis_results = analyzer.analyze_predictions(predictions, targets)
        
        # Generate comprehensive report
        report = analyzer.generate_report(analysis_results)
        
        self.logger.info("=== EVALUATION RESULTS ===")
        self.logger.info(report)
        
        # Log key metrics
        if 'direction_accuracy' in analysis_results:
            self.logger.info(f"🎯 Direction Accuracy: {analysis_results['direction_accuracy']:.4f}")
        if 'ohlc_mse' in analysis_results:
            self.logger.info(f"📊 OHLC MSE: {analysis_results['ohlc_mse']:.6f}")
        if 'volatility_mae' in analysis_results:
            self.logger.info(f"📈 Volatility MAE: {analysis_results['volatility_mae']:.6f}")
        
        # Log confidence statistics
        if confidence_scores:
            avg_confidence = np.mean(list(confidence_scores.values()))
            self.logger.info(f"🎯 Average Confidence: {avg_confidence:.4f}")
        
        return analysis_results
    
    def save_optimized_system(self):
        """Save the complete optimized system."""
        self.logger.info("=== SAVING OPTIMIZED SYSTEM ===")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # save_dir = Path(f"outputs/models/optimized_system_{timestamp}")
        save_dir = Path(f"outputs/models/optimized_system_latest")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save best models (robust to entries without explicit 'val_loss', e.g., best-by-accuracy)
        for model_name, best_info in self.best_models.items():
            model_path = save_dir / f"{model_name}_best.pth"
            # Derive a safe val_loss value
            metrics_dict = best_info.get('metrics', {}) if isinstance(best_info.get('metrics', {}), dict) else {}
            derived_val_loss = metrics_dict.get('val_loss', metrics_dict.get('loss', None))
            val_loss_to_save = best_info.get('val_loss', derived_val_loss)
            payload = {
                'model_state_dict': {k: v.cpu().clone().detach() for k, v in best_info['model_state'].items()},
                'epoch': best_info.get('epoch', -1),
                'val_loss': val_loss_to_save,
                'metrics': metrics_dict,
            }
            # Attach model-specific config if available
            try:
                cfg = getattr(self.config, model_name, {})
                payload['config'] = cfg.__dict__ if hasattr(cfg, '__dict__') else cfg
            except Exception:
                payload['config'] = {}
            torch.save(payload, model_path)
            self.logger.info(f"💾 Saved {model_name} to {model_path}")
        
        # Save calibration
        calibration_path = save_dir / "calibration.pkl"
        self.predictor.save_calibration(str(calibration_path))
        
        # Save configuration
        config_path = save_dir / "config_used.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        # Save preprocessing artifacts (scaler and selected features) if available
        try:
            # Try to get scaler from multiple possible locations
            scaler = None
            
            # Method 1: Direct access (for backward compatibility)
            scaler = getattr(self.data_pipeline, 'scaler', None)
            
            # Method 2: From orchestrator's normalizer (current architecture)
            if scaler is None and hasattr(self.data_pipeline, 'orchestrator'):
                normalizer = getattr(self.data_pipeline.orchestrator, 'normalizer', None)
                if normalizer is not None:
                    scaler = getattr(normalizer, 'scaler', None)
            
            # Method 3: From orchestrator directly (fallback)
            if scaler is None and hasattr(self.data_pipeline, 'orchestrator'):
                scaler = getattr(self.data_pipeline.orchestrator, 'scaler', None)
            
            # Get selected features
            selected_features = []
            if hasattr(self.data_pipeline, 'get_selected_features'):
                try:
                    selected_features = self.data_pipeline.get_selected_features()
                except Exception:
                    selected_features = []
                    
            # Save scaler if found
            if scaler is not None:
                scaler_path = save_dir / 'preprocessing_scaler.pkl'
                joblib.dump(scaler, scaler_path)
                self.logger.info(f"💾 Saved fitted scaler to {scaler_path}")
            else:
                self.logger.warning(f"⚠️ No fitted scaler found to save - prediction may require retraining")

            # Always write selected_features.json (empty list if not available)
            features_path = save_dir / 'selected_features.json'
            with open(features_path, 'w') as f:
                json.dump({'selected_features': selected_features}, f, indent=2)
            self.logger.info(f"💾 Saved selected features ({len(selected_features)} features) to {features_path}")
            
        except Exception as e:
            self.logger.warning(f"⚠️ Failed to save preprocessing artifacts: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())

        # Save training history
        history_path = save_dir / "training_history.json"
        with open(history_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_history = {}
            for model_name, history in self.training_history.items():
                serializable_history[model_name] = {
                    'train_loss': history['train_loss'],
                    'val_loss': history['val_loss']
                }
            json.dump(serializable_history, f, indent=2)
        
        self.logger.info(f"✅ Complete optimized system saved to {save_dir}")
        return save_dir
    
    def run_training(self):
        """Run the complete optimization pipeline with enhanced progress tracking."""
        self.logger.info("🚀 STARTING COMPLETE OPTIMIZATION PIPELINE 🚀")
        start_time = datetime.now()
        
        try:
            # Phase 1: Data Preparation
            self.prepare_data()
            
            # Phase 2: Model Training
            self.create_models()
            
            # Train each model with progress tracking
            for model_name, model in self.models.items():
                self.train_individual_model(model_name, model)
            
            # Phase 3: Ensemble Setup
            self.setup_ensemble()
            
            # Phase 4: Save System
            save_path = self.save_optimized_system()

            # Phase 5: Evaluation (config-gated)
            if not self.config.get('evaluation', {}).get('skip_after_training', False):
                results = self.evaluate_system()
            else:
                self.logger.info("⏭️  Skipping evaluation phase as configured (evaluation.skip_after_training=true)")
                results = {}
            
            # Final summary
            end_time = datetime.now()
            total_time = end_time - start_time
            
            self.logger.info("🎉 OPTIMIZATION PIPELINE COMPLETED SUCCESSFULLY! 🎉")
            self.logger.info(f"⏱️  Total Time: {total_time}")
            self.logger.info(f"🤖 Models Trained: {len(self.models)}")
            self.logger.info(f"💾 Best Models: {len(self.best_models)}")
            self.logger.info(f"📁 System Saved: {save_path}")
            
            # Performance summary
            self.performance_tracker.save_performance_report()
            
            return {
                'success': True,
                'save_path': save_path,
                'results': results,
                'training_time': total_time,
                'models_trained': list(self.models.keys())
            }
            
        except Exception as e:
            self.logger.error(f"❌ Optimization pipeline failed: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return {
                'success': False,
                'error': str(e),
                'models_trained': list(self.models.keys()) if hasattr(self, 'models') else []
            }

    def _get_device(self) -> torch.device:
        """Get appropriate device for training."""
        hardware_config = self.config.get('hardware', {})
        device_preference = hardware_config.get('device', 'auto')
        
        if device_preference == 'auto':
            if torch.cuda.is_available():
                device = torch.device('cuda')
                self.logger.info(f"🚀 Using GPU: {torch.cuda.get_device_name()}")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device('mps')
                self.logger.info("🚀 Using Apple Metal Performance Shaders (MPS)")
            else:
                device = torch.device('cpu')
                self.logger.info("🚀 Using CPU")
        else:
            actual_device = 'cuda' if device_preference == 'cuda' and torch.cuda.is_available() else 'cpu'
            if device_preference != actual_device:
                self.logger.warning(f"GPU not available, using CPU instead")
            device = torch.device(actual_device)
            self.logger.info(f"🚀 Using device: {device}")

        return device
