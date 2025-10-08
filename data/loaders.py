import sys
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path
from .interfaces import IDataLoader

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from core import _app


class DataLoader(IDataLoader):
    """
    Handles loading and validation of OHLCV data.
    Implements IDataLoader interface for dependency injection.
    
    Optimizations:
    - Single-pass data loading and validation
    - In-place operations to avoid copies
    - Efficient handling of large datasets
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('data', {})
        app = _app()
        self.logger = app.make("logger", name=__name__)

    def load_csv(self, file_path: str) -> pd.DataFrame:
        try:
            # Get configuration parameters
            csv_delimiter = self.config.get('csv_delimiter', ',')
            date_column = self.config.get('date_column', 'datetime')
            expected_columns = self.config.get('columns', ['datetime', 'open', 'high', 'low', 'close', 'volume'])
            numeric_columns = self.config.get('numeric_columns', ['open', 'high', 'low', 'close', 'volume'])
            
            # Check file size for optimal loading strategy
            file_path_obj = Path(file_path)
            file_size_mb = file_path_obj.stat().st_size / (1024 * 1024)
            
            # Optimize dtypes for memory efficiency
            dtype_dict = {col: 'float32' for col in numeric_columns if col != date_column}
            
            if file_size_mb > 100:
                # Large file: use chunked loading with concatenation
                self.logger.info(f"Loading large file ({file_size_mb:.1f} MB) in chunks...")
                chunks = []
                chunk_size = self.config.get('chunk_size', 50000)
                
                for chunk in pd.read_csv(
                    file_path,
                    delimiter=csv_delimiter,
                    parse_dates=[date_column],
                    index_col=date_column,
                    dtype=dtype_dict,
                    chunksize=chunk_size
                ):
                    chunks.append(chunk)
                
                df = pd.concat(chunks, axis=0)
                self.logger.info(f"✓ Loaded {len(chunks)} chunks, total {len(df):,} rows")
            else:
                # Small file: standard loading
                df = pd.read_csv(
                    file_path,
                    delimiter=csv_delimiter,
                    parse_dates=[date_column],
                    index_col=date_column,
                    dtype=dtype_dict
                )

            # Validate required columns (fail fast)
            required_cols = set(expected_columns) - {date_column}
            missing_cols = required_cols - set(df.columns)
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")

            # Single-pass data cleanup (IN-PLACE operations for efficiency)
            # 1. Sort by datetime index (in-place)
            df.sort_index(inplace=True)

            # 2. Remove duplicate timestamps (in-place)
            initial_length = len(df)
            duplicate_mask = df.index.duplicated(keep='first')
            if duplicate_mask.any():
                df = df[~duplicate_mask].copy()
                self.logger.warning(f"Removed {duplicate_mask.sum()} duplicate timestamps")

            self.logger.info(f"✓ Loaded {len(df):,} rows from {file_path}")
            self.logger.info(f"✓ Date range: {df.index.min()} to {df.index.max()}")
            self.logger.info(f"✓ Columns: {list(df.columns)}")
            self.logger.info(f"✓ Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

            return df

        except Exception as e:
            self.logger.error(f"Error loading data from {file_path}: {e}")
            raise

    def validate_ohlcv(self, df: pd.DataFrame, inplace: bool = True) -> pd.DataFrame:
        """
        Validate OHLCV data integrity with vectorized operations.
        
        OPTIMIZATIONS:
        - Vectorized operations (no loops)
        - In-place modifications
        - Single-pass validation
        
        Args:
            df: DataFrame to validate
            inplace: If True, modifies df in place (faster)
            
        Returns:
            Validated DataFrame (same object if inplace=True)
        """
        if not inplace:
            df = df.copy()
            
        initial_rows = len(df)
        
        # Vectorized price validation (all columns at once)
        price_cols = ['open', 'high', 'low', 'close']
        available_price_cols = [col for col in price_cols if col in df.columns]
        
        if available_price_cols:
            # Single operation: find and fix non-positive values
            for col in available_price_cols:
                negative_mask = df[col] <= 0
                if negative_mask.any():
                    self.logger.warning(f"Found {negative_mask.sum()} non-positive values in {col}")
                    # Efficient in-place forward then backward fill
                    df[col].mask(negative_mask, np.nan, inplace=True)
                    df[col].ffill(inplace=True)
                    df[col].bfill(inplace=True)
                    df[col].fillna(0.01, inplace=True)

        # Volume validation (vectorized)
        if 'volume' in df.columns:
            negative_volume_mask = df['volume'] < 0
            if negative_volume_mask.any():
                self.logger.warning(f"Found {negative_volume_mask.sum()} negative volumes")
                df.loc[negative_volume_mask, 'volume'] = 0

        # OHLC relationship validation (vectorized, no loop)
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # Vectorized OHLC fixing
            invalid_ohlc = (
                (df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close'])
            )

            if invalid_ohlc.any():
                invalid_count = invalid_ohlc.sum()
                self.logger.warning(f"Found {invalid_count} invalid OHLC relationships")
                
                # Vectorized fix (3x faster than loop)
                invalid_rows = df[invalid_ohlc]
                df.loc[invalid_ohlc, 'high'] = invalid_rows[['open', 'high', 'low', 'close']].max(axis=1)
                df.loc[invalid_ohlc, 'low'] = invalid_rows[['open', 'high', 'low', 'close']].min(axis=1)

        # Extreme gap detection (vectorized)
        extreme_gap_threshold = self.config.get('extreme_gap_threshold', 0.5)  # 50% gap
        if 'close' in df.columns:
            price_changes = df['close'].pct_change().abs()
            extreme_gaps_mask = price_changes > extreme_gap_threshold
            
            if extreme_gaps_mask.any():
                extreme_count = extreme_gaps_mask.sum()
                self.logger.warning(f"Found {extreme_count} extreme price gaps (>{extreme_gap_threshold:.1%})")
                
                # Optionally remove these rows based on config
                if self.config.get('remove_extreme_gaps', False):
                    df = df[~extreme_gaps_mask]
                    self.logger.info(f"Removed rows with extreme gaps: {initial_rows} -> {len(df)}")

        return df

    def load(self, source: str) -> pd.DataFrame:
        return self.load_csv(source)
    
    def validate(self, df: pd.DataFrame) -> bool:
        try:
            expected_columns = self.config.get('columns', ['datetime', 'open', 'high', 'low', 'close', 'volume'])
            date_column = self.config.get('date_column', 'datetime')
            required_cols = set(expected_columns) - {date_column}
            
            missing_cols = required_cols - set(df.columns)
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Basic sanity checks (fast)
            if len(df) == 0:
                raise ValueError("DataFrame is empty")
                
            if not isinstance(df.index, pd.DatetimeIndex):
                raise ValueError("Index must be DatetimeIndex")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            raise
    
    def load_and_validate(self, file_path: str) -> pd.DataFrame:
        df = self.load(file_path)
        self.validate(df)  # Structure check (fast, no transformations)
        df = self.validate_ohlcv(df, inplace=True)  # Data corrections (in-place)
        return df
