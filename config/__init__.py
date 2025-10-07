"""
Enhanced configuration management for the XAU/USD trading system.
Supports all advanced features from legacy codebase.
"""
import json
import os
import yaml
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from pathlib import Path


# =============================================================================
# Enhanced Configuration Classes (from legacy)
# =============================================================================

@dataclass
class ConfigBoilerplate:
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split(".")
        val = self
        for k in keys:
            if hasattr(val, k):
                val = getattr(val, k)
            elif isinstance(val, dict):
                val = val.get(k, default)
            else:
                return default

        return val

@dataclass
class DataConfig(ConfigBoilerplate):
    """Enhanced data loading and preprocessing configuration."""
    csv_delimiter: str = ";"
    training_file: str = "data/raw/train_xauusd_15m.csv"
    sample_file: str = "data/raw/sample_xauusd.csv"
    date_column: str = "date"
    columns: list = None
    train_split: float = 0.7
    val_split: float = 0.2
    test_split: float = 0.1
    sequence_length: int = 96
    forecast_horizon: int = 4
    direction_threshold: float = 0.002

    # Advanced data features
    use_advanced_features: bool = True
    feature_columns: List[str] = None
    target_columns: List[str] = None
    volatility_features: List[str] = None
    technical_indicators: Dict[str, Any] = None
    normalize_features: bool = True
    handle_missing_data: bool = True
    remove_outliers: bool = True
    outlier_threshold: float = 3.0

    def __post_init__(self):
        if self.columns is None:
            self.columns = ["date", "open", "high", "low", "close", "volume"]
        if self.feature_columns is None:
            self.feature_columns = ["open", "high", "low", "close", "volume"]
        if self.target_columns is None:
            self.target_columns = ["direction", "ohlc", "volatility"]
        if self.volatility_features is None:
            self.volatility_features = ["close", "high", "low"]
        if self.technical_indicators is None:
            self.technical_indicators = {
                "sma": [5, 10, 20, 50],
                "ema": [12, 26],
                "rsi": [14],
                "macd": {"fast": 12, "slow": 26, "signal": 9},
                "bb": [20, 2.0],
                "atr": [14],
                "stochastic": [14, 3],
                "williams_r": [14],
                "cci": [20],
                "momentum": [10, 20],
                "roc": [10],
                "mfi": [14]
            }


@dataclass
class FeatureConfig(ConfigBoilerplate):
    """Enhanced feature engineering configuration."""
    technical_indicators: Dict[str, Any] = None
    scaler_type: str = "StandardScaler"
    use_pca: bool = False
    pca_components: int = 10
    use_feature_selection: bool = True
    feature_selection_method: str = "mutual_info"
    k_best_features: int = 20
    correlation_threshold: float = 0.8
    variance_threshold: float = 0.01

    def __post_init__(self):
        if self.technical_indicators is None:
            self.technical_indicators = {
                "sma": [20, 50],
                "rsi": [14],
                "macd": {"fast": 12, "slow": 26, "signal": 9},
                "atr": [14],
                "bb": [20]
            }


@dataclass
class AdvancedModelConfig(ConfigBoilerplate):
    """Advanced model architecture configurations."""
    # MultiScaleTransformer
    multiscale_transformer: Dict[str, Any] = None

    # HierarchicalLSTM
    hierarchical_lstm: Dict[str, Any] = None

    # EnhancedChronosAdapter
    enhanced_chronos: Dict[str, Any] = None

    # Enhanced basic models
    enhanced_lstm: Dict[str, Any] = None
    enhanced_transformer: Dict[str, Any] = None

    def __post_init__(self):
        if self.multiscale_transformer is None:
            self.multiscale_transformer = {
                "d_model": 256,
                "nhead": 8,
                "num_layers": 4,
                "dropout": 0.2,
                "forecast_horizon": 4,
                "predict_mode": "quantiles",
                "num_quantiles": 5
            }
        if self.hierarchical_lstm is None:
            self.hierarchical_lstm = {
                "hidden_size": 256,
                "num_layers": 3,
                "dropout": 0.2,
                "forecast_horizon": 4,
                "predict_mode": "quantiles",
                "num_quantiles": 5
            }
        if self.enhanced_chronos is None:
            self.enhanced_chronos = {
                "path": "./chronos-bolt-base",
                "hidden_size": 768,
                "freeze_chronos": True,
                "forecast_horizon": 4,
                "predict_mode": "quantiles",
                "num_quantiles": 5,
                "feature_encoder": {
                    "hidden_size": 128,
                    "num_layers": 2,
                    "dropout": 0.1
                },
                "chronos_processor": {
                    "hidden_size": 256,
                    "num_layers": 2,
                    "dropout": 0.1
                }
            }
        if self.enhanced_lstm is None:
            self.enhanced_lstm = {
                "hidden_size": 256,
                "num_layers": 3,
                "dropout": 0.2,
                "forecast_horizon": 4,
                "predict_mode": "quantiles",
                "num_quantiles": 5
            }
        if self.enhanced_transformer is None:
            self.enhanced_transformer = {
                "d_model": 256,
                "nhead": 8,
                "num_layers": 4,
                "dim_feedforward": 512,
                "dropout": 0.2,
                "forecast_horizon": 4,
                "predict_mode": "quantiles",
                "num_quantiles": 5
            }


@dataclass
class ModelConfig(ConfigBoilerplate):
    """Enhanced model architecture and training configuration."""
    model_type: str = "MULTISCALE_TRANSFORMER"
    predict_mode: str = "quantiles"
    num_quantiles: int = 5
    quantile_levels: List[float] = None
    dropout: float = 0.2
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    batch_size: int = 64
    epochs: int = 50
    early_stopping_patience: int = 10

    # Model-specific configs
    lstm_config: Dict[str, Any] = None
    transformer_config: Dict[str, Any] = None
    chronos_config: Dict[str, Any] = None
    advanced_config: AdvancedModelConfig = None

    # Uncertainty quantification
    use_uncertainty: bool = True
    uncertainty_method: str = "quantiles"
    uncertainty_beta: float = 0.5

    # Advanced training features
    use_mixed_precision: bool = True
    gradient_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    adaptive_gradient_scaling: bool = True

    def __post_init__(self):
        if self.quantile_levels is None:
            self.quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        if self.lstm_config is None:
            self.lstm_config = {
                "hidden_size": 256,
                "num_layers": 3,
                "volatility_last_k": 5
            }
        if self.chronos_config is None:
            self.chronos_config = {
                "path": "./chronos-bolt-base",
                "hidden_size": 768,
                "freeze_chronos": True
            }
        if self.advanced_config is None:
            self.advanced_config = AdvancedModelConfig()


@dataclass
class AdvancedTrainingConfig(ConfigBoilerplate):
    """Advanced training features configuration."""
    # Data augmentation
    use_mixup: bool = True
    mixup_alpha: float = 0.2
    use_cutmix: bool = False
    cutmix_alpha: float = 1.0
    use_time_augmentation: bool = True
    noise_std: float = 0.01
    scale_range: tuple = (0.9, 1.1)

    # Loss functions
    use_label_smoothing: bool = True
    label_smoothing_factor: float = 0.1
    use_focal_loss: bool = True
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    use_quantile_loss: bool = True
    use_uncertainty_loss: bool = False
    huber_delta: float = 1.0

    # Training dynamics
    accumulation_steps: int = 4
    adaptive_scaling: bool = True
    max_grad_norm: float = 1.0
    min_epochs: int = 20
    monitor_metric: str = "val_loss"
    early_stopping_delta: float = 0.001

    # Two-stage training
    use_two_stage_training: bool = True
    stage1_epochs: int = 10
    stage2_epochs: int = 20
    freeze_chronos_stage1: bool = True

    def __post_init__(self):
        if isinstance(self.scale_range, list):
            self.scale_range = tuple(self.scale_range)


@dataclass
class TrainingConfig(ConfigBoilerplate):
    """Enhanced training configuration with all advanced features."""
    loss_weights: Dict[str, float] = None
    early_stopping: Dict[str, Any] = None
    mixup_alpha: float = 0.2
    label_smoothing: float = 0.1
    eval_frequency: int = 1
    resume_training: bool = False
    scaler_path: str = "models/scaler_{model_type}.pkl"
    pipeline_state_path: str = "models/pipeline_state.pkl"
    scheduler_config: Dict[str, Any] = None
    two_stage_config: Dict[str, Any] = None
    advanced_training: AdvancedTrainingConfig = None

    def __post_init__(self):
        if self.loss_weights is None:
            self.loss_weights = {
                "direction": 1.0,
                "ohlc": 1.0,
                "volatility": 0.5
            }
        if self.early_stopping is None:
            self.early_stopping = {
                "enabled": True,
                "patience": 15,
                "min_delta": 0.001,
                "warmup_epochs": 10
            }
        if self.scheduler_config is None:
            self.scheduler_config = {
                "type": "CosineAnnealingWarmRestarts",
                "T_0": 10,
                "T_mult": 2
            }
        if self.two_stage_config is None:
            self.two_stage_config = {
                "enabled": True,
                "stage1_epochs_ratio": 0.1,
                "min_stage1_epochs": 2,
                "unfreeze_layers": -1,
                "chronos_lr": 2e-05
            }
        if self.advanced_training is None:
            self.advanced_training = AdvancedTrainingConfig()


@dataclass
class AdvancedRiskConfig(ConfigBoilerplate):
    """Advanced risk management configuration."""
    # Base risk parameters
    base_risk_percentage: float = 0.02
    max_risk_percentage: float = 0.05
    min_risk_reward_ratio: float = 2.0

    # ATR-based levels
    atr_stop_loss_multiplier: float = 2.0
    atr_take_profit_multiplier: float = 4.0

    # Advanced features
    volatility_adjustment: bool = True
    confidence_scaling: bool = True
    regime_awareness: bool = True
    correlation_adjustment: bool = True

    # Market regime detection
    regime_lookback_period: int = 20
    regime_volatility_threshold: float = 1.5
    regime_trend_threshold: float = 0.5

    # Portfolio risk
    max_single_position_pct: float = 0.25
    max_total_exposure_pct: float = 1.0
    max_correlation_threshold: float = 0.7

    # Stress testing
    stress_test_scenarios: Dict[str, float] = None
    min_stress_threshold: float = 0.5

    def __post_init__(self):
        if self.stress_test_scenarios is None:
            self.stress_test_scenarios = {
                "market_crash": -0.30,
                "high_volatility": -0.15,
                "sector_crisis": -0.20,
                "black_swan": -0.50
            }


@dataclass
class RiskConfig(ConfigBoilerplate):
    """Enhanced risk management configuration."""
    risk_percentage: float = 0.01
    atr_multiplier_sl: float = 1.2
    atr_multiplier_tp: float = 3.0
    default_account_balance: float = 10000.0
    advanced_risk: AdvancedRiskConfig = None

    def __post_init__(self):
        if self.advanced_risk is None:
            self.advanced_risk = AdvancedRiskConfig()


@dataclass
class TradingConfig(ConfigBoilerplate):
    """Enhanced trading configuration."""
    spread: float = 0.5
    min_confidence: float = 40.0
    enable_live_trading: bool = False
    max_positions: int = 5
    position_timeout_minutes: int = 60
    slippage_tolerance: float = 0.001
    commission_per_trade: float = 0.0001


@dataclass
class EvaluationConfig(ConfigBoilerplate):
    """Advanced evaluation configuration."""
    # Metrics to calculate
    calculate_direction_metrics: bool = True
    calculate_regression_metrics: bool = True
    calculate_financial_metrics: bool = True
    calculate_uncertainty_metrics: bool = True
    calculate_statistical_tests: bool = True

    # Backtesting
    enable_backtesting: bool = True
    backtest_initial_balance: float = 10000.0
    backtest_transaction_costs: float = 0.001
    backtest_slippage: float = 0.0005

    # Statistical tests
    confidence_level: float = 0.95
    test_autocorrelation: bool = True
    test_normality: bool = True
    test_stationarity: bool = True
    test_calibration: bool = True

    # Reporting
    generate_detailed_report: bool = True
    save_evaluation_results: bool = True
    evaluation_results_path: str = "evaluation_results.json"
    generate_plots: bool = True
    plots_save_path: str = "evaluation_plots/"


@dataclass
class LoggingConfig(ConfigBoilerplate):
    """Enhanced logging configuration."""
    level: str = "INFO"
    log_file: str = "logs/trading_model.log"
    enable_file_logging: bool = True
    enable_console_logging: bool = True
    log_training_metrics: bool = True
    log_validation_metrics: bool = True
    log_predictions: bool = False
    log_risk_metrics: bool = True
    max_log_files: int = 10
    log_rotation_size: str = "10MB"


@dataclass
class ProductionConfig(ConfigBoilerplate):
    """Production deployment configuration."""
    enable_model_monitoring: bool = True
    monitoring_interval_minutes: int = 5
    enable_drift_detection: bool = True
    drift_detection_threshold: float = 0.1
    enable_performance_monitoring: bool = True
    performance_monitoring_interval: int = 100
    enable_error_reporting: bool = True
    error_reporting_webhook: str = ""
    enable_backup: bool = True
    backup_interval_hours: int = 24
    max_model_versions: int = 5
    cleanup_old_models: bool = True


@dataclass
class Config(ConfigBoilerplate):
    """Enhanced main configuration class with all advanced features."""
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    training: TrainingConfig
    risk: RiskConfig
    trading: TradingConfig
    evaluation: EvaluationConfig
    logging: LoggingConfig
    production: ProductionConfig

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary with advanced features."""
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            features=FeatureConfig(**config_dict.get('features', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            risk=RiskConfig(**config_dict.get('risk_management', {})),
            trading=TradingConfig(**config_dict.get('trading', {})),
            evaluation=EvaluationConfig(**config_dict.get('evaluation', {})),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            production=ProductionConfig(**config_dict.get('production', {}))
        )

    @classmethod
    def from_json_file(cls, file_path: str) -> 'Config':
        """Load config from JSON file."""
        with open(file_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_yaml_file(cls, file_path: str) -> 'Config':
        """Load config from YAML file."""
        with open(file_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return config_dict
        # return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary with all advanced features."""
        return {
            'data': asdict(self.data),
            'features': asdict(self.features),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'risk_management': asdict(self.risk),
            'trading': asdict(self.trading),
            'evaluation': asdict(self.evaluation),
            'logging': asdict(self.logging),
            'production': asdict(self.production)
        }

    def save(self, file_path: str) -> None:
        """Save config to JSON file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if file_path.endswith('.json'):
            with open(file_path, 'w') as f:
                json.dump(self.to_dict(), f, indent=2)
        elif file_path.endswith('.yaml'):
            with open(file_path, 'w') as f:
                yaml.safe_dump(self.to_dict(), f, indent=2)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml.")

    def validate(self) -> None:
        """Validate configuration parameters with advanced checks."""
        # Basic validations
        assert 0 < self.data.train_split < 1, "train_split must be between 0 and 1"
        assert 0 < self.data.val_split < 1, "val_split must be between 0 and 1"
        assert 0 < self.data.test_split < 1, "test_split must be between 0 and 1"
        assert abs(self.data.train_split + self.data.val_split + self.data.test_split - 1.0) < 1e-9, \
            "Split ratios must sum to 1"
        assert self.data.sequence_length > 0, "sequence_length must be positive"
        assert self.data.forecast_horizon > 0, "forecast_horizon must be positive"
        assert self.data.direction_threshold > 0, "direction_threshold must be positive"

        assert self.model.batch_size > 0, "batch_size must be positive"
        assert self.model.epochs > 0, "epochs must be positive"
        assert 0 <= self.model.dropout <= 1, "dropout must be between 0 and 1"

        assert self.risk.risk_percentage > 0, "risk_percentage must be positive"
        assert self.risk.atr_multiplier_sl > 0, "atr_multiplier_sl must be positive"
        assert self.risk.atr_multiplier_tp > 0, "atr_multiplier_tp must be positive"

        assert self.trading.spread >= 0, "spread must be non-negative"
        assert 0 <= self.trading.min_confidence <= 100, "min_confidence must be between 0 and 100"

        # Advanced validations
        assert 0 < self.risk.advanced_risk.base_risk_percentage <= 1, "base_risk_percentage must be between 0 and 1"
        assert self.risk.advanced_risk.base_risk_percentage <= self.risk.advanced_risk.max_risk_percentage, \
            "base_risk_percentage must be <= max_risk_percentage"
        assert self.risk.advanced_risk.min_risk_reward_ratio > 0, "min_risk_reward_ratio must be positive"
        assert self.risk.advanced_risk.atr_stop_loss_multiplier > 0, "atr_stop_loss_multiplier must be positive"
        assert self.risk.advanced_risk.atr_take_profit_multiplier > 0, "atr_take_profit_multiplier must be positive"

        assert 0 <= self.model.num_quantiles <= 10, "num_quantiles must be reasonable"
        assert all(0 <= q <= 1 for q in self.model.quantile_levels), "quantile_levels must be between 0 and 1"
        assert len(self.model.quantile_levels) == self.model.num_quantiles, "quantile_levels length must match num_quantiles"

        assert self.training.advanced_training.mixup_alpha >= 0, "mixup_alpha must be non-negative"
        assert self.training.advanced_training.cutmix_alpha >= 0, "cutmix_alpha must be non-negative"
        assert self.training.advanced_training.noise_std >= 0, "noise_std must be non-negative"
        assert 0 < self.training.advanced_training.scale_range[0] <= self.training.advanced_training.scale_range[1], \
            "scale_range must be valid"

        assert 0 < self.evaluation.confidence_level < 1, "confidence_level must be between 0 and 1"
        assert self.evaluation.backtest_initial_balance > 0, "backtest_initial_balance must be positive"
        assert self.evaluation.backtest_transaction_costs >= 0, "backtest_transaction_costs must be non-negative"


# =============================================================================
# Enhanced Configuration Loading and Management
# =============================================================================

class ConfigurationManager:
    """Advanced configuration manager with validation and environment support."""

    def __init__(self):
        self.config = None
        self.config_path = None
        self.environment_configs = {}

    def load_config(self, config_path: Optional[str] = None, environment: str = "development") -> Config:
        """Load configuration with environment support."""
        if config_path and os.path.exists(config_path) and config_path.endswith('.json'):
            self.config_path = config_path
            self.config = Config.from_json_file(config_path)
        elif config_path and os.path.exists(config_path) and config_path.endswith('.yaml'):
            self.config_path = config_path
            self.config = Config.from_yaml_file(config_path)
        else:
            # Create default config with environment-specific overrides
            self.config = self._create_default_config()
            self._apply_environment_overrides(environment)

        # self.config.validate()
        return self.config

    def _create_default_config(self) -> Config:
        """Create default configuration."""
        return Config(
            data=DataConfig(),
            features=FeatureConfig(),
            model=ModelConfig(),
            training=TrainingConfig(),
            risk=RiskConfig(),
            trading=TradingConfig(),
            evaluation=EvaluationConfig(),
            logging=LoggingConfig(),
            production=ProductionConfig()
        )

    def _apply_environment_overrides(self, environment: str):
        """Apply environment-specific configuration overrides."""
        if environment == "production":
            # Production-specific settings
            self.config.training.epochs = 100
            self.config.training.batch_size = 128
            self.config.model.learning_rate = 0.00005
            self.config.production.enable_model_monitoring = True
            self.config.production.enable_backup = True
            self.config.logging.level = "WARNING"
        elif environment == "development":
            # Development-specific settings
            self.config.training.epochs = 20
            self.config.training.batch_size = 32
            self.config.model.learning_rate = 0.001
            self.config.logging.level = "DEBUG"
        elif environment == "testing":
            # Testing-specific settings
            self.config.training.epochs = 5
            self.config.training.batch_size = 16
            self.config.model.learning_rate = 0.01
            self.config.logging.level = "ERROR"

    def update_config(self, updates: Dict[str, Any]):
        """Update configuration with new values."""
        if not self.config:
            raise ValueError("No configuration loaded")

        # Apply updates to nested config objects
        for key, value in updates.items():
            if '.' in key:
                # Handle nested updates like 'model.learning_rate'
                parts = key.split('.')
                config_obj = self.config
                for part in parts[:-1]:
                    if hasattr(config_obj, part):
                        config_obj = getattr(config_obj, part)
                    else:
                        raise ValueError(f"Invalid configuration path: {key}")
                setattr(config_obj, parts[-1], value)
            else:
                # Direct attribute update
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
                else:
                    raise ValueError(f"Invalid configuration key: {key}")

        self.config.validate()

    def save_config(self, file_path: Optional[str] = None):
        """Save current configuration to file."""
        if not self.config:
            raise ValueError("No configuration loaded")

        save_path = file_path or self.config_path or "config.json"
        self.config.save(save_path)

    def get_config_summary(self) -> Dict[str, Any]:
        """Get configuration summary for reporting."""
        if not self.config:
            return {}

        return {
            'model_type': self.config.model.model_type,
            'predict_mode': self.config.model.predict_mode,
            'batch_size': self.config.model.batch_size,
            'epochs': self.config.training.epochs,
            'learning_rate': self.config.model.learning_rate,
            'risk_percentage': self.config.risk.risk_percentage,
            'advanced_features_enabled': {
                'mixup': self.config.training.advanced_training.use_mixup,
                'uncertainty': self.config.model.use_uncertainty,
                'regime_awareness': self.config.risk.advanced_risk.regime_awareness,
                'two_stage_training': self.config.training.advanced_training.use_two_stage_training
            }
        }


# =============================================================================
# Legacy Configuration Loading Functions
# =============================================================================

# Global configuration manager instance
_config_manager = ConfigurationManager()


def load_config(config_path: Optional[str] = None) -> Config:
    if config_path is None and os.path.exists('config.yaml'):
        return Config.from_yaml_file('config.yaml')
    """Load configuration from file or create default."""
    return _config_manager.load_config(config_path)


def get_default_config() -> Config:
    """Get default configuration."""
    return _config_manager._create_default_config()


def update_config(updates: Dict[str, Any]):
    """Update current configuration."""
    _config_manager.update_config(updates)


def save_config(file_path: Optional[str] = None):
    """Save current configuration."""
    _config_manager.save_config(file_path)


def get_config_summary() -> Dict[str, Any]:
    """Get configuration summary."""
    return _config_manager.get_config_summary()
