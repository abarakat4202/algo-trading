"""
Data Pipeline Orchestrator using Dependency Injection.

Orchestrates data pipeline components with clean separation of concerns:
- Delegates to injected services (IDataLoader, IDataPreprocessor, IFeatureEngineer)
- Coordinates workflow without implementing business logic
"""
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional, List

from data.features import FeatureEngineer
from data.loaders import DataLoader
from data.normalizers import DataNormalizer
from data.preprocessing import DataPreprocessor
from data.targets import TargetCreator

from .interfaces import IDataLoader, IDataPipelineOrchestrator, IDataPreprocessor, IFeatureEngineer, ITargetCreator, IDataNormalizer
from utils.logging import setup_logging

class DataPipelineOrchestrator(IDataPipelineOrchestrator):
    """
    Orchestrates data pipeline using dependency injection.
    
    Delegates all work to injected services:
    - IDataLoader: data loading and validation
    - IDataPreprocessor: cleaning and preprocessing
    - IFeatureEngineer: feature engineering
    - ITargetCreator: target creation
    - IDataNormalizer: feature normalization
    
    Coordinates workflow and maintains state (feature columns).
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 data_loader: IDataLoader,
                 preprocessor: IDataPreprocessor,
                 feature_engineer: IFeatureEngineer,
                 target_creator: ITargetCreator,
                 normalizer: IDataNormalizer):
        """
        Initialize orchestrator with injected dependencies.
        
        Args:
            config: System configuration
            data_loader: Injected data loader service
            preprocessor: Injected preprocessing service
            feature_engineer: Injected feature engineering service
            target_creator: Injected target creation service
            normalizer: Injected normalization service
        """
        self.config = config
        self.logger = setup_logging(config['logging'], self.__class__.__name__)
        
        # Injected dependencies
        self.data_loader: DataLoader = data_loader
        self.preprocessor: DataPreprocessor = preprocessor
        self.feature_engineer: FeatureEngineer = feature_engineer
        self.target_creator: TargetCreator = target_creator
        self.normalizer: DataNormalizer = normalizer
        
        self.scaler = self.normalizer.scaler
        # Pipeline state
        self.feature_columns = []
        self.selected_features = []
        self.scaler = self.normalizer.scaler
        self.cache = {}
        self.use_cache = config.get('data', {}).get('use_cache', True)
        self.use_parallel = config.get('data', {}).get('use_parallel_processing', True)
        self.chunk_size = config.get('data', {}).get('chunk_size', 10000)
    
    def load_and_preprocess_data(self, file_path: str) -> pd.DataFrame:
        """Optimized data loading with caching."""
        cache_key = f"preprocessed_{Path(file_path).stem}"
        
        if cache_key in self.cache:
            self.logger.info("Using cached preprocessed data")
            return self.cache[cache_key]
        
        # Delegate to orchestrator
        df = self._load_and_preprocess_data(file_path)
        
        # Cache the result
        self.cache[cache_key] = df
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimized feature engineering with parallel processing."""
        cache_key = f"features_{hash(str(df.shape))}"
        
        if cache_key in self.cache:
            self.logger.info("Using cached engineered features")
            return self.cache[cache_key]
        
        # Delegate to orchestrator
        df_enhanced = self._engineer_features(df)
        
        # Cache the result
        self.cache[cache_key] = df_enhanced
        return df_enhanced

    def _load_and_preprocess_data(self, file_path: str) -> pd.DataFrame:
        """
        Load and preprocess data by delegating to injected services.
        
        Args:
            file_path: Path to data file
            
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Starting data loading and preprocessing pipeline...")
        
        # Delegate to injected services
        df = self.data_loader.load(file_path)
        if not self.data_loader.validate(df):
            raise ValueError("Data validation failed")
        
        df = self.preprocessor.preprocess(df)
        
        self.logger.info(f"Data loading and preprocessing complete. Final shape: {df.shape}")
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features by delegating to injected feature engineer.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        self.logger.info("Starting feature engineering...")
        
        # Delegate to injected feature engineer
        df_engineered = self.feature_engineer.engineer_features(df)
        
        # Log feature summary
        feature_names = self.feature_engineer.get_feature_names()
        self.logger.info(f"Feature engineering complete. Created {len(feature_names)} features")
        
        return df_engineered
    
    def create_sequences_and_targets(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create features and targets by delegating to injected services.
        
        Args:
            df: Engineered DataFrame
            
        Returns:
            Tuple of (X, y_direction, y_ohlc, y_volatility)
        """
        # Feature selection strategy
        exclude_cols = self.config['data'].get('exclude_columns', 
                                             {'open', 'high', 'low', 'close', 'volume', 
                                              'hour', 'minute', 'day_of_week', 'month'})
        
        base_features = [col for col in df.columns if col not in exclude_cols]
        # Ensure raw OHLC are present at fixed positions [open, high, low, close] for models that rely on indices
        ohlc_order = [c for c in ['open', 'high', 'low', 'close'] if c in df.columns]
        # Remove any existing occurrences to avoid duplicates
        tail_features = [c for c in base_features if c not in ohlc_order]
        feature_cols = ohlc_order + tail_features
        self.feature_columns = feature_cols

        # Apply feature selection if enabled
        if self.config['features'].get('use_feature_selection', True):
            horizon = self.config['data'].get('forecast_horizon', 4)
            # Create target for feature selection
            dummy_target = df['close'].shift(-horizon).pct_change(horizon).fillna(0)
            feature_data = df[feature_cols].values.astype(np.float32)
            target_data = dummy_target.values.astype(np.float32)
            
            feature_data_selected, selected_feature_names = self.feature_engineer.select_features(
                feature_data, target_data, feature_cols
            )
            # Ensure OHLC remain included and positioned at indices 0..3 after selection
            sel = list(selected_feature_names)
            # Remove if present to reinsert in order
            sel = [c for c in sel if c not in ohlc_order]
            sel = ohlc_order + sel
            self.selected_features = sel
            feature_cols = sel
        
        # Delegate to target creator service
        return self.target_creator.create_targets(df, feature_cols)

    def normalize_features(self, X_train: np.ndarray, X_val: np.ndarray, 
                          X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.normalizer.normalize_splits(X_train, X_val, X_test)

    def get_feature_columns(self) -> List[str]:
        """Get list of all feature column names."""
        return self.feature_columns.copy()

    def get_selected_features(self) -> List[str]:
        """Get list of selected feature column names after feature selection."""
        return self.selected_features.copy() if self.selected_features else self.feature_columns.copy()

    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get summary of the entire pipeline configuration and results."""
        return {
            'data_loader': type(self.data_loader).__name__,
            'preprocessor': type(self.preprocessor).__name__,
            'feature_engineer': type(self.feature_engineer).__name__,
            'target_creator': type(self.target_creator).__name__,
            'normalizer': type(self.normalizer).__name__,
            'total_features': len(self.feature_columns),
            'selected_features': len(self.selected_features) if self.selected_features else len(self.feature_columns),
        }
