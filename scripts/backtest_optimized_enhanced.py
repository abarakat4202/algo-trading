#!/usr/bin/env python3
"""
Enhanced Optimized Backtesting Script for XAU/USD Trading System
Uses optimized models and enhanced predictions for comprehensive backtesting analysis.
"""
import sys
import os
from pathlib import Path
import traceback

from core import app
from data.interfaces import IDataPipelineOrchestrator

# Add project root to Python path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import argparse
import torch

from utils.logging import PerformanceTracker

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

from models.ensemble_predictor import Predictor
from models.factory import ModelFactory
from models.registry import register_all_models
from models.output_harmonizer import OutputHarmonizer
from analysis.visualization import TradingVisualizer
from analysis.evaluation import BacktestAnalyzer
from trading.signals import SignalGenerator
from utils.logging import setup_logging


class EnhancedBacktestEngine:
    """Enhanced backtesting engine using optimized models and prediction workflows."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)
        
        
        self.data_pipeline = app.make(IDataPipelineOrchestrator)
        self.predictor = Predictor(config)
        self.signal_generator = SignalGenerator(config)
        self.visualizer = TradingVisualizer(config)
        self.analyzer = BacktestAnalyzer(config)
        
        # Initialize output harmonizer for mixed-model ensembles
        forecast_horizon = config['data'].get('forecast_horizon', 4)
        num_quantiles = config['models'].get('temporal_fusion_transformer', {}).get('num_quantiles', 5)
        self.output_harmonizer = OutputHarmonizer(forecast_horizon, num_quantiles)
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        
        # Backtest state
        self.trades = []
        self.equity_curve = []
        self.signals_log = []
        self.portfolio_values = []
        
        # Model management
        self.loaded_models = []
        
        # Risk management
        self.risk_config = config.get('risk_management', {})
        self.max_position_size = self.risk_config.get('max_single_position_pct', 0.20)
        self.stop_loss_multiplier = self.risk_config.get('atr_stop_loss_multiplier', 1.8)
        self.take_profit_multiplier = self.risk_config.get('atr_take_profit_multiplier', 4.5)
        self.commission = self.risk_config.get('commission_per_trade', 0.0001)
        
        self.logger.info("📊 Enhanced Backtest Engine Initialized with DI and ModelFactory")
    
    def load_optimized_model(self, model_path: str) -> None:
        """Load optimized ensemble model from saved system using ModelFactory."""
        self.logger.info(f"Loading optimized model from {model_path}")
        
        model_dir = Path(model_path)
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        
        # Register all models in factory
        register_all_models()
        
        # Load all model files
        model_files = list(model_dir.glob('*.pth'))
        if not model_files:
            raise ValueError(f"No model files found in {model_path}")
        
        self.logger.info(f"Found {len(model_files)} model files")
        
        # Load each model via ModelFactory
        models = []
        validation_losses = []
        
        for model_file in model_files:
            try:
                model = self._load_model_via_factory(str(model_file))
                models.append(model)
                
                # Load validation loss from checkpoint
                checkpoint = torch.load(model_file, map_location='cpu')
                val_loss = checkpoint.get('val_loss', checkpoint.get('best_val_loss', 1.0))
                validation_losses.append(val_loss)
                
                self.logger.info(f"✅ Loaded {model_file.stem} (val_loss: {val_loss:.4f})")
                
            except Exception as e:
                self.logger.warning(f"Failed to load {model_file}: {e}")
                continue
        
        if not models:
            raise ValueError("No models could be loaded successfully")
        
        # Store loaded models
        self.loaded_models = models
        
        # Setup ensemble with loaded models
        ensemble_method = self.config.get('ensemble', {}).get('method', 'bayesian')
        self.predictor.setup_ensemble(
            ensemble_method,
            models,
            validation_losses=validation_losses
        )
        
        # Load calibration if available
        calibration_path = model_dir / "calibration.pkl"
        if calibration_path.exists():
            self.predictor.load_calibration(str(calibration_path))
            self.logger.info("✅ Model calibration loaded")
        
        self.logger.info(f"✅ Loaded ensemble with {len(models)} models via ModelFactory")
    
    def _load_model_via_factory(self, model_path: str) -> torch.nn.Module:
        """Load a single model using ModelFactory."""
        path = Path(model_path)
        name = path.stem.lower()
        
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
            model_type = 'temporal_fusion_transformer'
            self.logger.warning(f"Could not determine model type from '{name}', defaulting to {model_type}")
        
        # Get input size and forecast horizon
        input_size = self.config['features'].get('k_best_features', 100)
        forecast_horizon = self.config['data']['forecast_horizon']
        
        # Load checkpoint to infer input size
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            state_dict = {}
        
        # Try to infer input size from checkpoint
        for key, tensor in state_dict.items():
            if 'input_projection.weight' in key:
                input_size = tensor.shape[1]
                self.logger.info(f"Detected input size from checkpoint: {input_size}")
                break
        
        # Create model via ModelFactory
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
        
        model.eval()
        
        return model
    
    def prepare_backtest_data(self, data_path: str, start_date: Optional[str] = None, 
                             end_date: Optional[str] = None) -> pd.DataFrame:
        """Prepare data for backtesting with enhanced preprocessing."""
        self.logger.info(f"Preparing backtest data from {data_path}")
        
        # Load and preprocess data
        df = self.data_pipeline.load_and_preprocess_data(data_path)
        df = self.data_pipeline.engineer_features(df)
        
        # Apply date filtering if specified
        if start_date:
            df = df[df.index >= start_date]
            self.logger.info(f"Filtered data from {start_date}")
        
        if end_date:
            df = df[df.index <= end_date]
            self.logger.info(f"Filtered data until {end_date}")
        
        self.logger.info(f"📊 Prepared backtest dataset: {len(df)} periods")
        return df
    
    def run_walk_forward_backtest(self, df: pd.DataFrame, 
                                 initial_balance: float = 10000.0,
                                 sequence_length: int = None,
                                 forecast_horizon: int = None) -> Dict[str, Any]:
        """Run walk-forward backtesting with enhanced prediction models."""
        self.logger.info("🚀 Starting walk-forward backtesting...")
        
        # Get configuration parameters
        sequence_length = sequence_length or self.config['data'].get('sequence_length', 192)
        forecast_horizon = forecast_horizon or self.config['data'].get('forecast_horizon', 4)
        
        # Initialize portfolio
        balance = initial_balance
        position = None
        start_idx = sequence_length + forecast_horizon
        
        self.logger.info(f"📊 Starting from index {start_idx}, total periods: {len(df)}")
        
        for i in range(start_idx, len(df)):
            try:
                # Current market state
                current_time = df.index[i]
                current_price = float(df['close'].iloc[i])
                current_atr = float(df.get('atr_14', df.get('atr', pd.Series([0.01]))).iloc[i])
                
                # Update equity curve
                self._update_equity_curve(current_time, balance, position, current_price)
                
                # Check exit conditions for existing position
                if position is not None:
                    exit_result = self._check_position_exit(position, df.iloc[i], current_time)
                    if exit_result:
                        balance = self._execute_position_exit(position, exit_result, current_time, balance)
                        position = None
                
                # Generate signal if no active position
                if position is None:
                    signal_result = self._generate_trading_signal(df, i, sequence_length)
                    if signal_result:
                        position = self._execute_position_entry(signal_result, current_price, current_atr, current_time)
                        if position:
                            balance -= self.commission * current_price * position['size']
                
            except Exception as e:
                self.logger.warning(f"Error at index {i}: {e}")
                continue
        
        # Close final position if exists
        if position is not None:
            final_price = float(df['close'].iloc[-1])
            balance = self._execute_position_exit(position, {
                'reason': 'eod',
                'price': final_price,
                'time': df.index[-1]
            }, df.index[-1], balance)
        
        # Generate backtest results
        results = self._compile_backtest_results(df, initial_balance, balance)
        
        self.logger.info("✅ Backtesting completed successfully")
        return results
    
    def _update_equity_curve(self, timestamp: pd.Timestamp, balance: float, 
                            position: Optional[Dict], current_price: float):
        """Update equity curve with current portfolio value."""
        equity = balance
        
        # Add unrealized P&L if position exists
        if position:
            unrealized_pnl = self._calculate_unrealized_pnl(position, current_price)
            equity += unrealized_pnl
        
        self.equity_curve.append({
            'timestamp': timestamp.isoformat(),
            'equity': equity,
            'balance': balance,
            'unrealized_pnl': unrealized_pnl if position else 0,
            'has_position': position is not None
        })
    
    def _calculate_unrealized_pnl(self, position: Dict, current_price: float) -> float:
        """Calculate unrealized P&L for current position."""
        side = position['side']
        size = position['size']
        entry_price = position['entry_price']
        
        if side == 'BUY':
            return (current_price - entry_weight) * size
        else:  # SELL
            return (entry_price - current_price) * size
    
    def _check_position_exit(self, position: Dict, current_bar: pd.Series, 
                            current_time: pd.Timestamp) -> Optional[Dict]:
        """Check if position should be exited based on stop-loss or take-profit."""
        side = position['side']
        high = float(current_bar['high'])
        low = float(current_bar['low'])
        
        exit_reason = None
        exit_price = None
        
        if side == 'BUY':
            # Check stop-loss (price moved down)
            if low <= position['stop_loss']:
                exit_reason = 'sl'
                exit_price = position['stop_loss']
            # Check take-profit (price moved up)
            elif high >= position['take_profit']:
                exit_reason = 'tp'
                exit_price = position['take_profit']
        else:  # SELL
            # Check stop-loss (price moved up)
            if high >= position['stop_loss']:
                exit_reason = 'sl'
                exit_price = position['stop_loss']
            # Check take-profit (price moved down)
            elif low <= position['take_profit']:
                exit_reason = 'tp'
                exit_price = position['take_profit']
        
        if exit_reason:
            return {
                'reason': exit_reason,
                'price': exit_price,
                'time': current_time
            }
        
        return None
    
    def _execute_position_exit(self, position: Dict, exit_info: Dict, 
                             exit_time: pd.Timestamp, balance: float) -> float:
        """Execute position exit and return new balance."""
        # Calculate P&L
        side = position['side']
        size = position['size']
        entry_price = position['entry_price']
        exit_price = exit_info['price']
        
        if side == 'BUY':
            pnl = (exit_price - entry_price) * size
        else:  # SELL
            pnl = (entry_price - exit_price) * size
        
        # Subtract commission
        commission_cost = self.commission * exit_price * size
        net_pnl = pnl - commission_cost
        
        # Update balance
        new_balance = balance + net_pnl
        
        # Record trade
        trade_record = {
            'entry_time': position['entry_time'],
            'entry_price': entry_price,
            'side': side,
            'size': size,
            'exit_time': exit_time.isoformat(),
            'exit_price': exit_price,
            'exit_reason': exit_info['reason'],
            'gross_pnl': pnl,
            'commission': commission_cost,
            'net_pnl': net_pnl,
            'balance': new_balance,
            'duration_minutes': int((exit_time - pd.to_datetime(position['entry_time'])).total_seconds() / 60)
        }
        
        self.trades.append(trade_record)
        self.logger.debug(f"Position closed: {side} @ {exit_price}, PnL: ${net_pnl:.2f}")
        
        return new_balance
    
    def _generate_trading_signal(self, df: pd.DataFrame, current_idx: int, 
                               sequence_length: int) -> Optional[Dict]:
        """Generate trading signal using enhanced prediction model."""
        try:
            # Prepare prediction window
            window_df = df.iloc[current_idx - sequence_length:current_idx]
            
            # Generate prediction using current prediction workflow
            # This would integrate with the existing prediction pipeline
            prediction_result = None  # Placeholder - would implement proper prediction
            
            if not prediction_result:
                return None
            
            # Convert to interpretable format for signal generation
            interpretable_prediction = self._convert_prediction_to_interpretable(
                prediction_result, window_df
            )
            
            # Generate signal using enhanced interpreter
            current_price = float(df['close'].iloc[current_idx])
            signal = self._create_enhanced_signal(interpretable_prediction, current_price)
            
            if signal:
                self.signals_log.append({
                    'timestamp': df.index[current_idx].isoformat(),
                    'signal': signal,
                    'prediction': interpretable_prediction
                })
            
            return signal
            
        except Exception as e:
            self.logger.warning(f"Signal generation failed at index {current_idx}: {e}")
            return None
    
    def _convert_prediction_to_interpretable(self, raw_prediction: Dict, df: pd.DataFrame) -> Dict:
        """Convert raw prediction to interpretable format for signal generation."""
        # This mimics the conversion from predict_optimized_enhanced.py
        interpretable = {}
        
        # Direction prediction
        if 'direction' in raw_prediction:
            direction_data = raw_prediction['direction']
            
            if isinstance(direction_data, dict) and 'probabilities' in direction_data:
                probs = direction_data['probabilities']
                prediction_idx = np.argmax(probs)
                confidence = float(np.max(probs))
                
                direction_map = {0: 'DOWN', 1: 'UP', 2: 'SIDEWAYS'}
                
                interpretable['direction'] = {
                    'prediction': direction_map.get(prediction_idx, 'UNKNOWN'),
                    'confidence': confidence,
                    'probabilities': {
                        'down': float(probs[0]),
                        'up': float(probs[1]),
                        'sideways': float(probs[2]) if len(probs) > 2 else 0.0
                    }
                }
        
        # OHLC predictions
        if 'ohlc' in raw_prediction:
            ohlc_data = raw_prediction['ohlc']
            current_price = float(df['close'].iloc[-1])
            
            if hasattr(ohlc_data, 'cpu'):
                ohlc_pred = ohlc_data.cpu().numpy()
            else:
                ohlc_pred = ohlc_data
            
            if len(ohlc_pred.shape) > 1:
                ohlc_pred = ohlc_pred[0]
            
            # Convert to interpretable OHLC prices
            forecast_horizon = self.config['data'].get('forecast_horizon', 4)
            forecast_prices = []
            
            for i in range(min(forecast_horizon, ohlc_pred.shape[0])):
                if len(ohlc_pred.shape) == 2 and ohlc_pred.shape[1] >= 4:
                    # 2D format: [forecast_horizon, 4]
                    c = ohlc_pred[i][3]  # Close price
                    predicted_price = current_price * (1 + c)
                    forecast_prices.append(float(predicted_price))
            
            interpretable['forecast_prices'] = forecast_prices[:1] if forecast_prices else [current_price]
        
        return interpretable
    
    def _create_enhanced_signal(self, prediction: Dict, current_price: float) -> Optional[Dict]:
        """Create enhanced trading signal from interpretable prediction."""
        # Min confidence threshold
        min_confidence = self.risk_config.get('min_confidence', 40) / 100
        
        # Check direction prediction
        if 'direction' not in prediction:
            return None
        
        direction_info = prediction['direction']
        confidence = direction_info.get('confidence', 0.0)
        direction = direction_info.get('prediction', 'UNKNOWN')
        
        if confidence < min_confidence or direction not in ['UP', 'DOWN']:
            return None
        
        # Get forecasted price
        forecast_prices = prediction.get('forecast_prices', [current_price])
        target_price = forecast_prices[0]
        
        # Determine signal type
        signal_type = 'BUY' if direction == 'UP' else 'SELL'
        
        # Calculate position size based on confidence and volatility
        confidence_multiplier = min(confidence * 2, 1.0)
        position_size = self.max_position_size * confidence_multiplier
        
        # Calculate stop-loss and take-profit levels
        if signal_type == 'BUY':
            stop_loss = current_price * (1 - self.stop_loss_multiplier * 0.01)
            take_profit = current_price * (1 + self.take_profit_multiplier * 0.01)
        else:  # SELL
            stop_loss = current_price * (1 + self.stop_loss_multiplier * 0.01)
            take_profit = current_price * (1 - self.take_profit_multiplier * 0.01)
        
        # Calculate risk-reward ratio
        risk = abs(current_price - stop_loss)
        reward = abs(take_profit - current_price)
        risk_reward_ratio = reward / risk if risk > 0 else 0
        
        signal = {
            'signal_type': signal_type,
            'direction': direction,
            'confidence': confidence,
            'entry_price': current_price,
            'target_price': target_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'position_size': position_size,
            'risk_reward_ratio': risk_reward_ratio,
            'timestamp': datetime.now().isoformat()
        }
        
        return signal
    
    def _execute_position_entry(self, signal: Dict, current_price: float, 
                               current_atr: float, current_time: pd.Timestamp) -> Optional[Dict]:
        """Execute position entry based on signal."""
        try:
            position = {
                'entry_time': current_time.isoformat(),
                'entry_price': current_price,
                'side': signal['signal_type'],
                'size': signal['position_size'],  # This would be calculated based on account size
                'stop_loss': signal['stop_loss'],
                'take_profit': signal['take_profit'],
                'signal': signal
            }
            
            self.logger.debug(f"Position opened: {signal['signal_type']} @ {current_price}")
            return position
            
        except Exception as e:
            self.logger.warning(f"Position entry failed: {e}")
            return None
    
    def _compile_backtest_results(self, df: pd.DataFrame, initial_balance: float, 
                                 final_balance: float) -> Dict[str, Any]:
        """Compile comprehensive backtest results."""
        trades_df = pd.DataFrame(self.trades) if self.trades else pd.DataFrame()
        equity_series = pd.Series([e['equity'] for e in self.equity_curve]) if self.equity_curve else pd.Series(dtype=float)
        
        # Basic performance metrics
        total_return = (final_balance - initial_balance) / initial_balance * 100
        num_trades = len(self.trades)
        
        if num_trades > 0:
            winning_trades = len(trades_df[trades_df['net_pnl'] > 0])
            losing_trades = len(trades_df[trades_df['net_pnl'] <= 0])
            win_rate = winning_trades / num_trades if num_trades > 0 else 0
            
            avg_trade_pnl = trades_df['net_pnl'].mean() if not trades_df.empty else 0
            max_drawdown = self._calculate_max_drawdown(equity_series)
            
            # Sharpe ratio
            daily_returns = equity_series.pct_change().dropna()
            sharpe_ratio = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() > 0 else 0
            
        else:
            winning_trades = losing_trades = win_rate = avg_trade_pnl = max_drawdown = sharpe_ratio = 0
        
        # Signals analysis
        signals_analysis = self._analyze_signals()
        
        results = {
            'backtest_summary': {
                'initial_balance': initial_balance,
                'final_balance': final_balance,
                'total_return_pct': total_return,
                'total_trades': num_trades,
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'win_rate': win_rate,
                'avg_trade_pnl': avg_trade_pnl,
                'max_drawdown': max_drawdown,
                'sharpe_ratio': sharpe_ratio,
                'total_signals': len(self.signals_log)
            },
            'trades': self.trades,
            'equity_curve': self.equity_curve,
            'signals_log': self.signals_log,
            'signals_analysis': signals_analysis,
            'config_used': self.config,
            'backtest_period': {
                'start': df.index[0].isoformat(),
                'end': df.index[-1].isoformat(),
                'total_periods': len(df)
            }
        }
        
        return results
    
    def _calculate_max_drawdown(self, equity_series: pd.Series) -> float:
        """Calculate maximum drawdown from equity curve."""
        if equity_series.empty or len(equity_series) < 2:
            return 0.0
        
        peak = equity_series.iloc[0]
        max_dd = 0.0
        
        for value in equity_series.iloc[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            max_dd = max(max_dd, dd)
        
        return max_dd * 100  # Return as percentage
    
    def _analyze_signals(self) -> Dict[str, Any]:
        """Analyze signal generation performance."""
        if not self.signals_log:
            return {'total_signals': 0, 'signal_frequency': 0}
        
        # Calculate signal frequency
        if len(self.signals_log) >= 2:
            start_time = pd.to_datetime(self.signals_log[0]['timestamp'])
            end_time = pd.to_datetime(self.signals_log[-1]['timestamp'])
            duration_hours = (end_time - start_time).total_seconds() / 3600
            signal_frequency = len(self.signals_log) / duration_hours if duration_hours > 0 else 0
        else:
            signal_frequency = 0
        
        # Analyze signal types
        signal_types = {}
        for signal_log in self.signals_log:
            signal_type = signal_log['signal']['signal_type']
            signal_types[signal_type] = signal_types.get(signal_type, 0) + 1
        
        # Analyze confidence distribution
        confidences = [signal_log['signal']['confidence'] for signal_log in self.signals_log]
        avg_confidence = np.mean(confidences) if confidences else 0
        
        return {
            'total_signals': len(self.signals_log),
            'signal_frequency_per_hour': signal_frequency,
            'signal_types': signal_types,
            'avg_confidence': avg_confidence,
            'confidence_distribution': {
                'min': min(confidences) if confidences else 0,
                'max': max(confidences) if confidences else 0,
                'std': np.std(confidences) if confidences else 0
            }
        }
    
    def generate_backtest_report(self, results: Dict[str, Any], 
                               save_path: Optional[str] = None) -> str:
        """Generate comprehensive backtest report."""
        summary = results['backtest_summary']
        
        report_lines = [
            "# Enhanced XAU/USD Trading System - Backtest Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Performance Summary",
            f"- Initial Balance: ${summary['initial_balance']:,.2f}",
            f"- Final Balance: ${summary['final_balance']:,.2f}",
            f"- Total Return: {summary['total_return_pct']:.2f}%",
            f"- Sharpe Ratio: {summary['sharpe_ratio']:.2f}",
            f"- Max Drawdown: {summary['max_drawdown']:.2f}%",
            "",
            "## Trading Statistics",
            f"- Total Trades: {summary['total_trades']}",
            f"- Win Rate: {summary['win_rate']:.1%}",
            f"- Winning Trades: {summary['winning_trades']}",
            f"- Losing Trades: {summary['losing_trades']}",
            f"- Avg Trade PnL: ${summary['avg_trade_pnl']:.2f}",
            "",
            "## Signals Analysis",
            f"- Total Signals: {summary['total_signals']}",
            ""
        ]
        
        signals_analysis = results.get('signals_analysis', {})
        if signals_analysis:
            report_lines.extend([
                f"- Signal Frequency: {signals_analysis.get('signal_frequency_per_hour', 0):.2f} signals/hour",
                f"- Average Confidence: {signals_analysis.get('avg_confidence', 0):.1%}",
                ""
            ])
        
        report_text = '\n'.join(report_lines)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report_text)
            self.logger.info(f"📄 Backtest report saved to {save_path}")
        
        return report_text
    
    def create_backtest_visualization(self, df: pd.DataFrame, results: Dict[str, Any]) -> Optional[str]:
        """Create comprehensive backtest visualization."""
        try:
            # Create equity curve plot
            equity_df = pd.DataFrame(self.equity_curve)
            equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])
            
            fig = self.visualizer.create_interactive_dashboard(df, results, [])
            
            # Save visualization
            viz_dir = Path(self.config.get('logging', {}).get('visualization_output_dir', 'outputs/visualizations'))
            viz_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            viz_path = viz_dir / f"backtest_dashboard_{timestamp}.html"
            
            fig.write_html(str(viz_path))
            self.logger.info(f"📈 Backtest visualization saved to {viz_path}")
            return str(viz_path)
            
        except Exception as e:
            self.logger.error(f"Failed to create backtest visualization: {e}")
            return None


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Enhanced XAU/USD Trading System - Optimized Backtesting')
    
    parser.add_argument('--config', '-c', type=str, default='config_optimized.yaml',
                       help='Configuration file path')
    parser.add_argument('--model', '-m', type=str, required=True,
                       help='Path to optimized model directory')
    parser.add_argument('--data', '-d', type=str, required=True,
                       help='Path to backtest data file')
    parser.add_argument('--output-dir', type=str, default='outputs/backtest',
                       help='Output directory for results')
    parser.add_argument('--initial-balance', type=float, default=10000.0,
                       help='Initial account balance')
    parser.add_argument('--start-date', type=str,
                       help='Start date for backtest (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str,
                       help='End date for backtest (YYYY-MM-DD)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate backtest visualization')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress detailed output')
    
    return parser.parse_args()


def main():
    """Main function for enhanced backtesting."""
    args = parse_arguments()
    app.boot(args.config)
    config = app.config
    try:
        
        
        # Initialize backtest engine
        backtest_engine = EnhancedBacktestEngine(config)
        
        # Load optimized model
        backtest_engine.load_optimized_model(args.model)
        
        # Prepare backtest data
        df = backtest_engine.prepare_backtest_data(
            args.data, 
            args.start_date, 
            args.end_date
        )
        
        # Run backtest
        results = backtest_engine.run_walk_forward_backtest(
            df, 
            args.initial_balance
        )
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = output_dir / f"backtest_results_{timestamp}.json"
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Generate report
        report_path = output_dir / f"backtest_report_{timestamp}.md"
        report = backtest_engine.generate_backtest_report(results, str(report_path))
        
        # Create visualization if requested
        viz_path = None
        if args.visualize:
            viz_path = backtest_engine.create_backtest_visualization(df, results)
        
        if not args.quiet:
            print("\n📊 BACKTEST RESULTS SUMMARY")
            print("=" * 50)
            
            summary = results['backtest_summary']
            print(f"Initial Balance: ${summary['initial_balance']:,.2f}")
            print(f"Final Balance: ${summary['final_balance']:,.2f}")
            print(f"Total Return: {summary['total_return_pct']:.2f}%")
            print(f"Total Trades: {summary['total_trades']}")
            print(f"Win Rate: {summary['win_rate']:.1%}")
            print(f"Sharpe Ratio: {summary['sharpe_ratio']:.2f}")
            print(f"Max Drawdown: {summary['max_drawdown']:.2f}%")
            
            print(f"\n📁 Results saved to: {results_path}")
            print(f"📄 Report saved to: {report_path}")
            if viz_path:
                print(f"📈 Visualization: {viz_path}")
            print("=" * 50)
        
        return 0
        
    except Exception as e:
        print(f"❌ Backtesting failed: {e}")
        if not args.quiet:
            print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())
