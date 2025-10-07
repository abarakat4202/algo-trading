#!/usr/bin/env python3
"""
Enhanced Optimized Training Script for XAU/USD Trading System
All advanced techniques with progress tracking, speed optimizations, and configuration awareness.
"""
import argparse
import pprint
import sys
import os
from pathlib import Path

from sklearn.base import check_is_fitted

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
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import optimized components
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
            
from data.orchestrator import DataPipelineOrchestrator
# Model management with factory pattern
from models.factory import ModelFactory
from models.registry import register_all_models
from models.advanced_training import AdvancedTrainingManager
from models.ensemble_predictor import Predictor
from utils import setup_logging, MetricsLogger, PerformanceTracker
from analysis import ModelAnalyzer


class ProgressTracker:
    """Enhanced progress tracking with ETA and performance monitoring."""
    
    def __init__(self, total_epochs: int, logger):
        self.total_epochs = total_epochs
        self.start_time = time.time()
        self.epoch_times = []
        self.logger = logger
        self.best_val_loss = float('inf')
        self.epoch_without_improvement = 0
        self.pbar = tqdm(total=total_epochs, desc="Training Progress", position=0, leave=True)
        
    def update_epoch(self, epoch: int, train_metrics: Dict, val_metrics: Dict, 
                     training_state: Dict, model_name: str = ""):
        """Update progress with comprehensive metrics."""
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        # Calculate ETA
        if epoch > 0:
            avg_epoch_time = elapsed / (epoch + 1)
            remaining_epochs = self.total_epochs - epoch - 1
            eta_seconds = remaining_epochs * avg_epoch_time
            eta = datetime.fromtimestamp(current_time + eta_seconds)
        else:
            eta = "Calculating..."
            avg_epoch_time = 0
        
        # Track best validation loss
        current_val_loss = val_metrics.get('loss', float('inf'))
        if current_val_loss < self.best_val_loss:
            self.best_val_loss = current_val_loss
            self.epoch_without_improvement = 0
        else:
            self.epoch_without_improvement += 1
        
        # Memory usage
        memory_info = self._get_memory_info()
        
        # Progress bar
        progress_pct = ((epoch + 1) / self.total_epochs) * 100
        
        # Log comprehensive progress
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"📊 EPOCH {epoch+1}/{self.total_epochs} - {model_name}")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"⏱️  Progress: {progress_pct:.1f}% | ETA: {eta}")
        self.logger.info(f"📈 Training - Loss: {train_metrics.get('loss', 0):.4f}")
        self.logger.info(f"📉 Validation - Loss: {current_val_loss:.4f} | Best: {self.best_val_loss:.4f}")
        self.logger.info(f"🎯 Direction Accuracy: {val_metrics.get('direction_accuracy', 0):.4f}")
        self.logger.info(f"🔄 Stage: {training_state.get('training_stage', {}).get('name', 'Unknown')}")
        self.logger.info(f"💾 Memory: {memory_info}")
        self.logger.info(f"⏰ Epoch Time: {avg_epoch_time:.2f}s | No Improvement: {self.epoch_without_improvement}")
        
        # Update tqdm progress bar with key metrics
        eta_str = eta.strftime('%H:%M:%S') if isinstance(eta, datetime) else str(eta)
        self.pbar.set_postfix({
            'val_loss': f"{current_val_loss:.4f}",
            'best': f"{self.best_val_loss:.4f}",
            'dir_acc': f"{val_metrics.get('direction_accuracy', 0):.3f}",
            'ETA': eta_str
        })
        self.pbar.update(1)
        
        # Store epoch time
        self.epoch_times.append(avg_epoch_time)
    
    def _get_memory_info(self) -> str:
        """Get current memory usage information."""
        try:
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024**3
                gpu_reserved = torch.cuda.memory_reserved() / 1024**3
                return f"GPU: {gpu_memory:.2f}GB/{gpu_reserved:.2f}GB"
            else:
                ram_percent = psutil.virtual_memory().percent
                return f"RAM: {ram_percent:.1f}%"
        except:
            return "Memory info unavailable"
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary."""
        total_time = time.time() - self.start_time
        self.pbar.close()  # Close progress bar
        return {
            'total_time': total_time,
            'avg_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            'best_val_loss': self.best_val_loss,
            'epochs_without_improvement': self.epoch_without_improvement,
            'total_epochs': self.total_epochs
        }

class OptimizedTrainingPipeline:
    """Complete optimized training pipeline with all advanced techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the optimized training pipeline."""
        self.config = config
        self.logger = self._setup_logging()
        self.device = self._get_device()
        self.app = app

        # Create orchestrator via DI
        self.data_pipeline: DataPipelineOrchestrator = self.app.make(IDataPipelineOrchestrator)

        self.training_manager = AdvancedTrainingManager(self.config)
        self.predictor = Predictor(self.config)
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        self.metrics_logger = MetricsLogger()
        
        # Training state
        self.models = {}
        self.best_models = {}
        self.training_history = {}
        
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
    
    def _setup_logging(self):
        """Setup comprehensive logging."""
        log_config = self.config.get('logging', {})
        return setup_logging(log_config, name='optimized_trading_system')
    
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
            'enhanced_multiscale_transformer': ('enhanced_multiscale_transformer', 'emt'),
            'optimized_hierarchical_lstm': ('optimized_hierarchical_lstm', 'optimized_hlstm'),
            'enhanced_chronos': ('enhanced_chronos', 'enhanced_chronos'),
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
        num_workers = min(cpu_workers, os.cpu_count() or 8)  # Use up to 8 workers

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
        progress_tracker = ProgressTracker(epochs, self.logger)
        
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
        
        
        train_loader, val_loader = self.create_dataloaders(train_dataset, val_dataset, y_dir_train, batch_size, num_workers, prefetch_factor)
        
        # Setup optimizer and scheduler
        optimizer, scheduler = self.training_manager.setup_optimizer_and_scheduler(
            model, epochs
        )
        
        # Setup enhanced loss function with class balancing
        from utils.loss_utils import create_loss_function
        criterion = create_loss_function(self.config)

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
        training_history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        
        for epoch in range(epochs):
            # Training epoch with mixed precision
            model.train()
            train_metrics = self._train_epoch_optimized(
                model, train_loader, optimizer, criterion, epoch, use_amp, scaler
            )
            
            # Validation epoch
            model.eval()
            val_metrics = self._validate_epoch_optimized(
                model, val_loader, criterion, use_amp
            )
            
            # Update scheduler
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
            
            # Save best model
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
            
            # Memory cleanup
            if epoch % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Finalize training (SWA if applicable)
        swa_model = self.training_manager.finalize_training()
        if swa_model:
            self.logger.info("🔄 Applied Stochastic Weight Averaging")
            # Evaluate SWA model and use if better
            swa_val_loss = self._evaluate_model(swa_model, val_loader, criterion)
            if swa_val_loss < best_val_loss:
                self.best_models[model_name]['model_state'] = {k: v.cpu().clone().detach() for k, v in swa_model.state_dict().items()}
                self.best_models[model_name]['val_loss'] = swa_val_loss
                self.logger.info("✅ SWA model selected as best")
        
        self.training_history[model_name] = training_history
        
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
            val_loader = DataLoader(
                val_dataset, 
                batch_size=batch_size, 
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
                prefetch_factor=4,
                persistent_workers=True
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
            val_loader = DataLoader(
                val_dataset, 
                batch_size=batch_size, 
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
                prefetch_factor=4,
                persistent_workers=True
            )

        return train_loader, val_loader
    
    def compile_model(self, model, model_name):
        use_compile = self.config.get('training', {}).get('use_model_compilation', False)
        
        # ✅ FIX: Skip compilation for models with quantile operations or dynamic dimensions
        skip_compile_models = [
            # 'optimized_hlstm',  # Has dynamic stride issues in multi-scale pooling
            # 'enhanced_multiscale_transformer'  # Has quantile operations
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

    def _train_epoch_optimized(self, model, train_loader, optimizer, criterion, epoch, use_amp, scaler):
        """Optimized training epoch with mixed precision and gradient accumulation."""
        total_loss = 0.0
        num_batches = 0
        
        # Get gradient accumulation steps
        accumulation_steps = self.config['training'].get('accumulation_steps', 1)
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
            collapse_info = detect_class_collapse(np.array(all_predictions), threshold=0.85)

            if collapse_info['collapsed']:
                self.logger.warning(
                    f"   ⚠️  CLASS COLLAPSE DETECTED! Dominant class {collapse_info['dominant_class']} "
                    f"has {collapse_info['dominant_ratio']:.1%} of predictions (entropy: {collapse_info['entropy']:.3f})"
                )
        
        avg_loss = total_loss / len(val_loader)
        metrics = {
            'loss': avg_loss,
            'val_loss': avg_loss,  # Duplicate for early stopping compatibility
            'direction_accuracy': total_correct / total_samples if total_samples > 0 else 0.0,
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
        save_dir = Path(f"outputs/models/optimized_system_{timestamp}")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save best models
        for model_name, best_info in self.best_models.items():
            model_path = save_dir / f"{model_name}_best.pth"
            torch.save({
                'model_state_dict': best_info['model_state'],
                'epoch': best_info['epoch'],
                'val_loss': best_info['val_loss'],
                'metrics': best_info['metrics'],
                'config': getattr(self.config, model_name, {}).__dict__ if hasattr(getattr(self.config, model_name, {}), '__dict__') else getattr(self.config, model_name, {}),
            }, model_path)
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
    
    def run_complete_optimization(self):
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


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Enhanced XAU/USD Trading System - Training')
    parser.add_argument('--config', '-c', type=str, default='config_optimized.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')

    return parser.parse_args()


def main():
    
    """Main function to run enhanced optimized training."""
    print("🚀 XAU/USD Enhanced Optimized Trading System 🚀")
    print("="*60)

    args = parse_arguments()
    config_path = args.config
    app.boot(config_path)
    
    # Load configuration
    config = load_config(args.config)
    
    # Add debug mode if specified
    if args.debug:
        config['logging']['level'] = 'DEBUG'
        config['training']['epochs'] = 5  # Reduced for debugging
        print("🐛 Debug mode enabled - reduced epochs for testing")

    # Initialize pipeline
    training_pipeline = OptimizedTrainingPipeline(config)
    
    # Run complete optimization
    results = training_pipeline.run_complete_optimization()
    
    if results['success']:
        print("\n✅ OPTIMIZATION SUCCESSFUL!")
        print(f"📁 System saved to: {results['save_path']}")
        print(f"⏱️  Training time: {results['training_time']}")
        print(f"🤖 Models trained: {', '.join(results['models_trained'])}")
    else:
        print("\n❌ OPTIMIZATION FAILED!")
        print(f"💥 Error: {results['error']}")
        print(f"🤖 Models completed: {', '.join(results['models_trained'])}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
