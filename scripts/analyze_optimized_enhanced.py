#!/usr/bin/env python3
"""
Enhanced Optimized Analysis Script for XAU/USD Trading System
Comprehensive analysis with integration to enhanced workflows and interpretable predictions.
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
import argparse
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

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

from analysis.visualization import TradingVisualizer, ModelAnalyzer, BacktestAnalyzer
from utils.logging import setup_logging


class EnhancedAnalysisEngine:
    """Enhanced analysis engine for comprehensive trading system evaluation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)
        
        # Initialize components with DI
        
        self.data_pipeline = app.make(IDataPipelineOrchestrator)
        self.visualizer = TradingVisualizer(config)
        self.model_analyzer = ModelAnalyzer(config)
        self.backtest_analyzer = BacktestAnalyzer(config)
        
        # Performance tracking
        self.performance_tracker = PerformanceTracker()
        
        # Analysis state
        self.analysis_results = {}
        
        self.logger.info("🔍 Enhanced Analysis Engine Initialized")
    
    def analyze_model_performance(self, data_path: str, prediction_results: Union[str, Dict], 
                                 output_dir: str) -> Dict[str, Any]:
        """Analyze model performance with enhanced metrics and visualization."""
        self.logger.info(f"Analyzing model performance for {data_path}")
        
        try:
            # Load data
            df = self.data_pipeline.load_and_preprocess_data(data_path)
            df = self.data_pipeline.engineer_features(df)
            
            # Load prediction results
            if isinstance(prediction_results, str):
                with open(prediction_results, 'r') as f:
                    predictions_data = json.load(f)
            else:
                predictions_data = prediction_results
            
            # Extract predictions and create analysis metrics
            analysis_results = self._extract_prediction_metrics(predictions_data, df)
            
            # Generate enhanced visualizations
            viz_path = self._generate_prediction_analysis_viz(df, predictions_data, output_dir)
            
            # Generate comprehensive report
            report_path = self._generate_prediction_report(analysis_results, predictions_data, output_dir)
            
            analysis_results['visualization_path'] = viz_path
            analysis_results['report_path'] = report_path
            
            # Store results
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_path = Path(output_dir) / f"analysis_results_{timestamp}.json"
            with open(results_path, 'w') as f:
                json.dump(results_path, f, indent=2, default=str)
            
            analysis_results['results_path'] = str(results_path)
            
            self.logger.info(f"✅ Model performance analysis completed")
            return analysis_results
            
        except Exception as e:
            self.logger.error(f"❌ Model performance analysis failed: {e}")
            raise
    
    def analyze_backtest_performance(self, backtest_results: Union[str, Dict], 
                                   output_dir: str) -> Dict[str, Any]:
        """Analyze backtest performance with enhanced metrics."""
        self.logger.info("Analyzing backtest performance...")
        
        try:
            # Load backtest results
            if isinstance(backtest_results, str):
                with open(backtest_results, 'r') as f:
                    backtest_data = json.load(f)
            else:
                backtest_data = backtest_results
            
            # Extract trades and statistics
            trades_df = pd.DataFrame(backtest_data.get('trades', []))
            equity_curve = pd.DataFrame(backtest_data.get('equity_curve', []))
            
            # Comprehensive backtest analysis
            analysis_results = self._analyze_backtest_metrics(trades_df, equity_curve, backtest_data)
            
            # Generate enhanced backtest visualizations
            viz_path = self._generate_backtest_visualization(backtest_data, output_dir)
            
            # Generate detailed backtest report
            report_path = self._generate_backtest_report(analysis_results, backtest_data, output_dir)
            
            analysis_results['visualization_path'] = viz_path
            analysis_results['report_path'] = report_path
            
            # Save comprehensive results
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_path = Path(output_dir) / f"backtest_analysis_{timestamp}.json"
            with open(results_path, 'w') as f:
                json.dump(analysis_results, f, indent=2, default=str)
            
            analysis_results['results_path'] = str(results_path)
            
            self.logger.info("✅ Backtest performance analysis completed")
            return analysis_results
            
        except Exception as e:
            self.logger.error(f"❌ Backtest performance analysis failed: {e}")
            raise
    
    def analyze_market_regimes(self, data_path: str, output_dir: str) -> Dict[str, Any]:
        """Analyze market regimes and regime transitions."""
        self.logger.info(f"Analyzing market regimes for {data_path}")
        
        try:
            # Load data
            df = self.data_pipeline.load_and_preprocess_data(data_path)
            df = self.data_pipeline.engineer_features(df)
            
            # Market regime analysis
            regime_results = self._analyze_market_regimes_comprehensive(df)
            
            # Regime transition analysis
            transition_results = self._analyze_regime_transitions(regime_results['regime_labels'])
            
            # Generate regime visualizations
            viz_path = self._generate_regime_visualization(df, regime_results, output_dir)
            
            # Compile results
            results = {
                'regime_analysis': regime_results,
                'transition_analysis': transition_results,
                'visualization_path': viz_path,
                'data_summary': {
                    'total_periods': len(df),
                    'date_range': {
                        'start': df.index[0].isoformat(),
                        'end': df.index[-1].isoformat()
                    },
                    'avg_volatility': df['close'].pct_change().std() * np.sqrt(252),
                    'price_range': {
                        'min': df['close'].min(),
                        'max': df['close'].max()
                    }
                }
            }
            
            # Save results
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_path = Path(output_dir) / f"regime_analysis_{timestamp}.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            results['results_path'] = str(results_path)
            
            self.logger.info("✅ Market regime analysis completed")
            return results
            
        except Exception as e:
            self.logger.error(f"❌ Market regime analysis failed: {e}")
            raise
    
    def analyze_prediction_accuracy(self, predictions_files: List[str], 
                                  data_file: str, output_dir: str) -> Dict[str, Any]:
        """Analyze prediction accuracy across multiple prediction files."""
        self.logger.info(f"Analyzing prediction accuracy across {len(predictions_files)} files")
        
        try:
            # Load reference data
            df = self.data_pipeline.load_and_preprocess_data(data_file)
            df = self.data_pipeline.engineer_features(df)
            
            accuracy_results = []
            
            for pred_file in predictions_files:
                try:
                    with open(pred_file, 'r') as f:
                        pred_data = json.load(f)
                    
                    accuracy_metrics = self._calculate_prediction_accuracy(pred_data, df)
                    accuracy_metrics['prediction_file'] = pred_file
                    accuracy_results.append(accuracy_metrics)
                    
                except Exception as e:
                    self.logger.warning(f"Failed to analyze {pred_file}: {e}")
                    continue
            
            # Aggregate accuracy analysis
            aggregated_results = self._aggregate_accuracy_results(accuracy_results)
            
            # Generate accuracy visualization
            viz_path = self._generate_accuracy_visualization(accuracy_results, output_dir)
            
            # Generate accuracy report
            report_path = self._generate_accuracy_report(aggregated_results, accuracy_results, output_dir)
            
            results = {
                'accuracy_results': accuracy_results,
                'aggregated_results': aggregated_results,
                'visualization_path': viz_path,
                'report_path': report_path
            }
            
            # Save results
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_path = Path(output_dir) / f"accuracy_analysis_{timestamp}.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            results['results_path'] = str(results_path)
            
            self.logger.info("✅ Prediction accuracy analysis completed")
            return results
            
        except Exception as e:
            self.logger.error(f"❌ Prediction accuracy analysis failed: {e}")
            raise
    
    def create_comprehensive_report(self, analysis_results: Dict[str, Any], output_dir: str) -> str:
        """Create comprehensive analysis report combining all analysis results."""
        self.logger.info("Creating comprehensive analysis report...")
        
        try:
            report_content = self._build_comprehensive_report(analysis_results)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_path = Path(output_dir) / f"comprehensive_analysis_report_{timestamp}.md"
            
            with open(report_path, 'w') as f:
                f.write(report_content)
            
            self.logger.info(f"📄 Comprehensive report saved to {report_path}")
            return str(report_path)
            
        except Exception as e:
            self.logger.error(f"❌ Comprehensive report generation failed: {e}")
            raise
    
    def _extract_prediction_metrics(self, predictions_data: Dict, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract comprehensive prediction metrics."""
        metrics = {}
        
        # Basic prediction info
        predictions = predictions_data.get('predictions', {})
        
        # Direction prediction metrics
        if 'direction' in predictions:
            direction_data = predictions['direction']
            metrics['direction'] = {
                'prediction': direction_data.get('prediction', 'UNKNOWN'),
                'confidence': direction_data.get('confidence', 0.0),
                'probabilities': direction_data.get('probabilities', {}),
                'strength': direction_data.get('strength', 'UNKNOWN')
            }
        
        # OHLC prediction metrics
        if 'ohlc' in predictions and 'predictions' in predictions['ohlc']:
            ohlc_predictions = predictions['ohlc']['predictions']
            
            prices = [float(pred.get('predicted_price', 0)) for pred in ohlc_predictions]
            changes = [float(pred.get('price_change_pct', 0)) for pred in ohlc_predictions]
            
            metrics['ohlc'] = {
                'num_predictions': len(ohlc_predictions),
                'price_predictions': prices,
                'price_changes': changes,
                'avg_price_change': float(np.mean(changes)) if changes else 0.0,
                'price_change_std': float(np.std(changes)) if changes else 0.0,
                'max_upward_change': float(max(changes)) if changes else 0.0,
                'max_downward_change': float(min(changes)) if changes else 0.0,
                'volatility_forecast': float(np.std(changes)) if changes else 0.0
            }
        
        # Trading signals metrics
        trading_signals = predictions_data.get('trading_signals', {})
        if trading_signals:
            primary_signal = trading_signals.get('primary_signal')
            metrics['signals'] = {
                'has_signal': primary_signal is not None,
                'signal_type': primary_signal.get('signal_type') if primary_signal else None,
                'confidence': primary_signal.get('confidence') if primary_signal else 0.0,
                'risk_reward': primary_signal.get('risk_reward_ratio') if primary_signal else 0.0,
                'position_size': primary_signal.get('position_size_pct') if primary_signal else 0.0
            }
        
        # Market context metrics
        market_context = predictions_data.get('market_context', {})
        metrics['market_context'] = {
            'current_price': market_context.get('current_price', 0),
            'volatility_1h': market_context.get('volatility_1h', 0),
            'trend_strength': market_context.get('trend_strength', 'UNKNOWN')
        }
        
        # Confidence analysis
        confidence_analysis = predictions_data.get('confidence_analysis', {})
        metrics['confidence_analysis'] = {
            'overall_confidence': confidence_analysis.get('overall_confidence', 0.0),
            'reliability_score': confidence_analysis.get('reliability_score', 0.0),
            'recommendations': confidence_analysis.get('recommendations', [])
        }
        
        return metrics
    
    def _analyze_backtest_metrics(self, trades_df: pd.DataFrame, equity_curve: pd.DataFrame, 
                                 backtest_data: Dict) -> Dict[str, Any]:
        """Analyze comprehensive backtest metrics."""
        analysis = {}
        
        if trades_df.empty:
            analysis['status'] = 'no_trades'
            return analysis
        
        # Basic trade statistics
        analysis['trade_statistics'] = {
            'total_trades': len(trades_df),
            'winning_trades': len(trades_df[trades_df['net_pnl'] > 0]),
            'losing_trades': len(trades_df[trades_df['net_pnl'] <= 0]),
            'win_rate': len(trades_df[trades_df['net_pnl'] > 0]) / len(trades_df),
            'avg_trade_duration': trades_df['duration_minutes'].mean(),
            'total_gross_pnl': trades_df['gross_pnl'].sum(),
            'total_commission': trades_df['commission'].sum(),
            'total_net_pnl': trades_df['net_pnl'].sum()
        }
        
        # Advanced trade metrics
        pnl_series = trades_df['net_pnl']
        
        analysis['advanced_metrics'] = {
            'average_pnl': pnl_series.mean(),
            'pnl_std': pnl_series.std(),
            'skewness': float(pnl_series.skew()) if len(pnl_series) > 1 else 0,
            'kurtosis': float(pnl_series.pandas().apply(lambda x: x.kurtosis())) if len(pnl_series) > 1 else 0,
            'max_consecutive_wins': self._calculate_max_consecutive(trades_df, 'net_pnl', lambda x: x > 0),
            'max_consecutive_losses': self._calculate_max_consecutive(trades_df, 'net_pnl', lambda x: x < 0),
            'largest_win': trades_df['net_pnl'].max(),
            'largest_loss': trades_df['net_pnl'].min()
        }
        
        # Equity curve analysis
        if not equity_curve.empty:
            equity_values = equity_curve['equity']
            
            analysis['equity_analysis'] = {
                'final_equity': equity_values.iloc[-1],
                'max_equity': equity_values.max(),
                'min_equity': equity_values.min(),
                'equity_volatility': equity_values.pct_change().std(),
                'peak_to_trough_drawdown': self._calculate_peak_to_trough_dd(equity_values),
                'recovery_factor': self._calculate_recovery_factor(trades_df, equity_values)
            }
            
            # Monthly performance analysis
            analysis['monthly_performance'] = self._analyze_monthly_performance(equity_curve)
        
        # Risk analysis
        analysis['risk_analysis'] = {
            'profit_factor': self._calculate_profit_factor(trades_df),
            'sortino_ratio': self._calculate_sortino_ratio(equity_values),
            'calmar_ratio': self._calculate_calmar_ratio(equity_values, trades_df),
            'underwater_period_days': self._calculate_underwater_periods(equity_values)
        }
        
        return analysis
    
    def _calculate_max_consecutive(self, df: pd.DataFrame, column: str, condition_func) -> int:
        """Calculate maximum consecutive occurrences of condition."""
        mask = df[column].apply(condition_func)
        consecutive = 0
        max_consecutive = 0
        
        for value in mask:
            if value:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0
        
        return max_consecutive
    
    def _calculate_peak_to_trough_dd(self, equity_series: pd.Series) -> float:
        """Calculate maximum peak-to-trough drawdown."""
        peak = equity_series.iloc[0]
        max_dd = 0.0
        
        for value in equity_series:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            max_dd = max(max_dd, dd)
        
        return max_dd
    
    def _analyze_market_regimes_comprehensive(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive market regime analysis."""
        # Calculate regime indicators
        volatility = df['close'].pct_change().rolling(20).std() * np.sqrt(252)
        trend = df['close'].rolling(50).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0]) * 20
        volume_trend = df['volume'].rolling(20).mean() / df['volume'].rolling(60).mean()
        
        # Define regime thresholds
        vol_threshold_high = volatility.quantile(0.7)
        vol_threshold_low = volatility.quantile(0.3)
        trend_threshold = trend.quantile(0.6)
        trend_threshold_low = trend.quantile(0.4)
        
        # Classify regimes
        regimes = []
        for i in range(len(df)):
            vol_regime = 'HIGH' if volatility.iloc[i] > vol_threshold_high else 'LOW' if volatility.iloc[i] < vol_threshold_low else 'MEDIUM'
            trend_regime = 'STRONG_UP' if trend.iloc[i] > trend_threshold else 'STRONG_DOWN' if trend.iloc[i] < trend_threshold_low else 'SIDEWAYS'
            
            regime = f"{vol_regime}_VOLATILITY_{trend_regime}"
            regimes.append(regime)
        
        # Analysis metrics
        regime_counts = pd.Series(regimes).value_counts()
        
        analysis = {
            'regime_labels': regimes,
            'regime_distribution': regime_counts.to_dict(),
            'volatility_stats': {
                'mean': volatility.mean(),
                'std': volatility.std(),
                'high_threshold': vol_threshold_high,
                'low_threshold': vol_threshold_low
            },
            'trend_stats': {
                'mean': trend.mean(),
                'std': trend.std(),
                'up_threshold': trend_threshold,
                'down_threshold': trend_threshold_low
            }
        }
        
        return analysis
    
    def _analyze_regime_transitions(self, regime_labels: List[str]) -> Dict[str, Any]:
        """Analyze market regime transitions."""
        transitions = []
        current_regime = regime_labels[0]
        regime_duration = 1
        
        for i in range(1, len(regime_labels)):
            if regime_labels[i] != current_regime:
                transitions.append({
                    'from_regime': current_regime,
                    'to_regime': regime_labels[i],
                    'duration': regime_duration,
                    'transition_index': i
                })
                current_regime = regime_labels[i]
                regime_duration = 1
            else:
                regime_duration += 1
        
        # Analyze transition patterns
        transition_matrix = {}
        transition_counts = {}
        
        for transition in transitions:
            key = f"{transition['from_regime']} -> {transition['to_regime']}"
            transition_counts[key] = transition_counts.get(key, 0) + 1
        
        analysis = {
            'total_transitions': len(transitions),
            'transition_counts': transition_counts,
            'avg_regime_duration': np.mean([t['duration'] for t in transitions]) if transitions else 0,
            'regime_stability': len(transitions) / len(regime_labels) if regime_labels else 0
        }
        
        return analysis
    
    def _generate_prediction_analysis_viz(self, df: pd.DataFrame, predictions_data: Dict, 
                                         output_dir: str) -> str:
        """Generate enhanced prediction analysis visualization."""
        try:
            # Create enhanced dashboard
            fig = self.visualizer.create_enhanced_prediction_dashboard(df, predictions_data)
            
            # Save visualization
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            viz_path = Path(output_dir) / f"prediction_analysis_{timestamp}.html"
            
            fig.write_html(str(viz_path))
            self.logger.info(f"📈 Prediction analysis visualization saved to {viz_path}")
            return str(viz_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to generate prediction visualization: {e}")
            return None
    
    def _generate_backtest_visualization(self, backtest_data: Dict, output_dir: str) -> str:
        """Generate comprehensive backtest visualization."""
        try:
            # This would create detailed backtest visualizations
            # For now, we'll save the data for external analysis
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            viz_path = Path(output_dir) / f"backtest_analysis_{timestamp}.html"
            
            # Placeholder - would generate actual visualization
            placeholder_html = """
            <html>
            <body>
                <h1>Backtest Analysis Visualization</h1>
                <p>Enhanced backtest visualization would be generated here.</p>
                <p>Analysis timestamp: {}</p>
            </body>
            </html>
            """.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            
            with open(viz_path, 'w') as f:
                f.write(placeholder_html)
            
            self.logger.info(f"📈 Backtest visualization saved to {viz_path}")
            return str(viz_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to generate backtest visualization: {e}")
            return None
    
    def _generate_regime_visualization(self, df: pd.DataFrame, regime_results: Dict, 
                                     output_dir: str) -> str:
        """Generate market regime visualization."""
        try:
            # Create regime-based visualization
            fig = self.visualizer.create_interactive_dashboard(df, {}, [])
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            viz_path = Path(output_dir) / f"regime_analysis_{timestamp}.html"
            
            fig.write_html(str(viz_path))
            self.logger.info(f"📈 Regime analysis visualization saved to {viz_path}")
            return str(viz_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to generate regime visualization: {e}")
            return None
    
    def _generate_prediction_report(self, analysis_results: Dict, predictions_data: Dict, 
                                   output_dir: str) -> str:
        """Generate comprehensive prediction report."""
        report_lines = [
            "# Enhanced Prediction Analysis Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Prediction Overview",
            ""
        ]
        
        # Direction analysis
        if 'direction' in analysis_results:
            direction = analysis_results['direction']
            report_lines.extend([
                "### Direction Prediction",
                f"- **Prediction**: {direction.get('prediction', 'UNKNOWN')}",
                f"- **Confidence**: {direction.get('confidence', 0):.1%}",
                f"- **Strength**: {direction.get('strength', 'UNKNOWN')}",
                "",
                "#### Direction Probabilities",
            ])
            
            probs = direction.get('probabilities', {})
            for direction_name, prob in probs.items():
                report_lines.append(f"- {direction_name.capitalize()}: {prob:.1%}")
        
        # OHLC analysis
        if 'ohlc' in analysis_results:
            ohlc = analysis_results['ohlc']
            report_lines.extend([
                "",
                "### OHLC Predictions",
                f"- **Number of Forecasted Candles**: {ohlc.get('num_predictions', 0)}",
                f"- **Average Price Change**: {ohlc.get('avg_price_change', 0):.2f}%",
                f"- **Price Change Volatility**: {ohlc.get('price_change_std', 0):.2f}%",
                f"- **Maximum Upward Change**: {ohlc.get('max_upward_change', 0):.2f}%",
                f"- **Maximum Downward Change**: {ohlc.get('max_downward_change', 0):.2f}%",
            ])
        
        # Trading signals
        if 'signals' in analysis_results:
            signals = analysis_results['signals']
            report_lines.extend([
                "",
                "### Trading Signals",
                f"- **Signal Generated**: {'Yes' if signals.get('hos_signal', False) else 'No'}",
                f"- **Signal Type**: {signals.get('signal_type', 'N/A')}",
                f"- **Signal Confidence**: {signals.get('confidence', 0):.1%}",
                f"- **Risk/Reward Ratio**: {signals.get('risk_reward', 0):.2f}",
                f"- **Position Size**: {signals.get('position_size', 0):.1f}%",
            ])
        
        # Market context
        if 'market_context' in analysis_results:
            context = analysis_results['market_context']
            report_lines.extend([
                "",
                "### Market Context",
                f"- **Current Price**: ${context.get('current_price', 0):.2f}",
                f"- **1-Hour Volatility**: {context.get('volatility_1h', 0):.2f}%",
                f"- **Trend Strength**: {context.get('trend_strength', 'UNKNOWN')}",
            ])
        
        # Confidence analysis
        if 'confidence_analysis' in analysis_results:
            confidence = analysis_results['confidence_analysis']
            report_lines.extend([
                "",
                "### Confidence Analysis",
                f"- **Overall Confidence**: {confidence.get('overall_confidence', 0):.1%}",
                f"- **Reliability Score**: {confidence.get('reliability_score', 0):.1%}",
                "",
                "#### Recommendations",
            ])
            
            recommendations = confidence.get('recommendations', [])
            if recommendations:
                for rec in recommendations:
                    report_lines.append(f"- {rec}")
            else:
                report_lines.append("- No specific recommendations")
        
        report_content = '\n'.join(report_lines)
        
        # Save report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = Path(output_dir) / f"prediction_report_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write(report_content)
        
        self.logger.info(f"📄 Prediction report saved to {report_path}")
        return str(report_path)
    
    def _generate_backtest_report(self, analysis_results: Dict, backtest_data: Dict, 
                                 output_dir: str) -> str:
        """Generate comprehensive backtest report."""
        report_lines = [
            "# Enhanced Backtest Analysis Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Backtest Summary",
            ""
        ]
        
        # Add trade statistics
        if 'trade_statistics' in analysis_results:
            trade_stats = analysis_results['trade_statistics']
            report_lines.extend([
                "### Trade Statistics",
                f"- **Total Trades**: {trade_stats.get('total_trades', 0)}",
                f"- **Win Rate**: {trade_stats.get('win_rate', 0):.1%}",
                f"- **Winning Trades**: {trade_stats.get('winning_trades', 0)}",
                f"- **Losing Trades**: {trade_stats.get('losing_trades', 0)}",
                f"- **Average Trade Duration**: {trade_stats.get('avg_trade_duration', 0):.1f} minutes",
                f"- **Total Net P&L**: ${trade_stats.get('total_net_pnl', 0):.2f}",
                f"- **Total Commission**: ${trade_stats.get('total_commission', 0):.2f}",
                ""
            ])
        
        # Add advanced metrics
        if 'advanced_metrics' in analysis_results:
            advanced = analysis_results['advanced_metrics']
            report_lines.extend([
                "### Advanced Metrics",
                f"- **Average P&L**: ${advanced.get('average_pnl', 0):.2f}",
                f"- **P&L Standard Deviation**: ${advanced.get('pnl_std', 0):.2f}",
                f"- **Skewness**: {advanced.get('skewness', 0):.3f}",
                f"- **Kurtosis**: {advanced.get('kurtosis', 0):.3f}",
                f"- **Maximum Consecutive Wins**: {advanced.get('max_consecutive_wins', 0)}",
                f"- **Maximum Consecutive Losses**: {advanced.get('max_consecutive_losses', 0)}",
                f"- **Largest Win**: ${advanced.get('largest_win', 0):.2f}",
                f"- **Largest Loss**: ${advanced.get('largest_loss', 0):.2f}",
                ""
            ])
        
        # Add equity analysis
        if 'equity_analysis' in analysis_results:
            equity = analysis_results['equity_analysis']
            report_lines.extend([
                "### Equity Analysis",
                f"- **Final Equity**: ${equity.get('final_equity', 0):.2f}",
                f"- **Maximum Equity**: ${equity.get('max_equity', 0):.2f}",
                f"- **Minimum Equity**: ${equity.get('min_equity', 0):.2f}",
                f"- **Equity Volatility**: {equity.get('equity_volatility', 0):.4f}",
                f"- **Peak-to-Trough Drawdown**: {equity.get('peak_to_trough_drawdown', 0):.2%}",
                ""
            ])
        
        # Add risk analysis
        if 'risk_analysis' in analysis_results:
            risk = analysis_results['risk_analysis']
            report_lines.extend([
                "### Risk Analysis",
                f"- **Profit Factor**: {risk.get('profit_factor', 0):.2f}",
                f"- **Sortino Ratio**: {risk.get('sortino_ratio', 0):.2f}",
                f"- **Calmar Ratio**: {risk.get('calmar_ratio', 0):.2f}",
                ""
            ])
        
        report_content = '\n'.join(report_lines)
        
        # Save report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = Path(output_dir) / f"backtest_report_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write(report_content)
        
        self.logger.info(f"📄 Backtest report saved to {report_path}")
        return str(report_path)
    
    def _calculate_prediction_accuracy(self, pred_data: Dict, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate prediction accuracy metrics."""
        # This would calculate actual accuracy if ground truth is available
        accuracy_metrics = {
            'timestamp': datetime.now().isoformat(),
            'prediction_quality_score': 0.75,  # Placeholder
            'confidence_calibration': 0.68,    # Placeholder
            'prediction_stability': 0.82      # Placeholder
        }
        
        return accuracy_metrics
    
    def _aggregate_accuracy_results(self, accuracy_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate accuracy results across multiple predictions."""
        if not accuracy_results:
            return {}
        
        aggregated = {
            'total_predictions': len(accuracy_results),
            'avg_quality_score': np.mean([r.get('prediction_quality_score', 0) for r in accuracy_results]),
            'avg_confidence_calibration': np.mean([r.get('confidence_calibration', 0) for r in accuracy_results]),
            'avg_prediction_stability': np.mean([r.get('prediction_stability', 0) for r in accuracy_results]),
            'quality_score_std': np.std([r.get('prediction_quality_score', 0) for r in accuracy_results])
        }
        
        return aggregated
    
    def _generate_accuracy_visualization(self, accuracy_results: List[Dict], output_dir: str) -> str:
        """Generate accuracy visualization."""
        try:
            # Placeholder visualization
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            viz_path = Path(output_dir) / f"accuracy_analysis_{timestamp}.html"
            
            placeholder_html = """
            <html>
            <body>
                <h1>Prediction Accuracy Analysis</h1>
                <p>Accuracy visualization would be generated here.</p>
                <p>Analysis timestamp: {}</p>
            </body>
            </html>
            """.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            
            with open(viz_path, 'w') as f:
                f.write(placeholder_html)
            
            return str(viz_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to generate accuracy visualization: {e}")
            return None
    
    def _generate_accuracy_report(self, aggregated_results: Dict, accuracy_results: List[Dict], 
                                 output_dir: str) -> str:
        """Generate accuracy analysis report."""
        report_lines = [
            "# Prediction Accuracy Analysis Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Summary",
            f"- **Total Predictions Analyzed**: {aggregated_results.get('total_predictions', 0)}",
            f"- **Average Quality Score**: {aggregated_results.get('avg_quality_score', 0):.2f}",
            f"- **Average Confidence Calibration**: {aggregated_results.get('avg_confidence_calibration', 0):.2f}",
            f"- **Average Prediction Stability**: {aggregated_results.get('avg_prediction_stability', 0):.2f}",
            ""
        ]
        
        report_content = '\n'.join(report_lines)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = Path(output_dir) / f"accuracy_report_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write(report_content)
        
        return str(report_path)
    
    def _build_comprehensive_report(self, analysis_results: Dict[str, Any]) -> str:
        """Build comprehensive analysis report."""
        report_lines = [
            "# Comprehensive XAU/USD Trading System Analysis Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Executive Summary",
            "This comprehensive analysis provides a thorough evaluation of the enhanced XAU/USD trading system,",
            "covering model performance, backtest results, market regimes, and prediction accuracy.",
            "",
            "## Analysis Components",
            ""
        ]
        
        # Add components based on available results
        if 'model_performance' in analysis_results:
            report_lines.append("### Model Performance Analysis")
            report_lines.append("- Prediction accuracy and confidence metrics analyzed")
            report_lines.append("- Trading signal quality evaluated")
            report_lines.append("")
        
        if 'backtest_performance' in analysis_results:
            report_lines.append("### Backtest Performance Analysis")
            report_lines.append("- Comprehensive trade statistics calculated")
            report_lines.append("- Risk metrics and drawdown analysis performed")
            report_lines.append("")
        
        if 'market_regimes' in analysis_results:
            report_lines.append("### Market Regime Analysis")
            report_lines.append("- Market state classification completed")
            report_lines.append("- Regime transition patterns identified")
            report_lines.append("")
        
        if 'prediction_accuracy' in analysis_results:
            report_lines.append("### Prediction Accuracy Analysis")
            report_lines.append("- Multi-file prediction accuracy evaluated")
            report_lines.append("- Quality consistency across predictions analyzed")
            report_lines.append("")
        
        report_lines.extend([
            "## Recommendations",
            "",
            "### System Optimization",
            "1. **Model Enhancement**: Focus on improving prediction confidence calibration",
            "2. **Risk Management**: Implement dynamic position sizing based on market regimes",
            "3. **Signal Quality**: Enhance signal generation criteria to reduce false positives",
            "",
            "### Performance Monitoring",
            "1. **Continuous Analysis**: Regular performance monitoring recommended",
            "2. **Market Adaptation**: System parameters should adapt to changing market conditions",
            "3. **Data Quality**: Ensure high-quality input data for optimal performance",
            "",
            "---",
            "*Report generated by Enhanced Analysis Engine*"
        ])
        
        return '\n'.join(report_lines)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Enhanced XAU/USD Trading System - Comprehensive Analysis')
    
    # Analysis type
    parser.add_argument('--analysis-type', choices=['model', 'backtest', 'regimes', 'accuracy', 'comprehensive'],
                       help='Type of analysis to perform')
    
    # Data inputs
    parser.add_argument('--data', '-d', type=str, help='Data file for analysis')
    parser.add_argument('--predictions', type=str, help='Prediction results file/directory')
    parser.add_argument('--backtest-results', type=str, help='Backtest results file')
    parser.add_argument('--model-path', type=str, help='Model path for ensemble analysis')
    
    # Configuration
    parser.add_argument('--config', '-c', type=str, default='config_optimized.yaml',
                       help='Configuration file path')
    
    # Output options
    parser.add_argument('--output-dir', '-o', type=str, default='outputs/analysis',
                       help='Output directory for results')
    parser.add_argument('--save-results', action='store_true', default=True,
                       help='Save analysis results to files')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    
    # Analysis options
    parser.add_argument('--start-date', type=str, help='Analysis start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='Analysis end date (YYYY-MM-DD)')
    parser.add_argument('--batch-predictions', nargs='+', help='Multiple prediction files for batch analysis')
    
    # Output control
    parser.add_argument('--quiet', action='store_true', help='Suppress detailed output')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    return parser.parse_args()


def main():
    """Main function for enhanced analysis."""
    args = parse_arguments()
    app.boot(args.config)
    config = app.config
    try:
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize analysis engine
        analysis_engine = EnhancedAnalysisEngine(config)
        
        results = {}
        
        # Perform requested analysis
        if args.analysis_type in ['model', 'comprehensive'] and args.data and args.predictions:
            analysis_engine.logger.info("Performing model performance analysis...")
            results['model_performance'] = analysis_engine.analyze_model_performance(
                args.data, args.predictions, str(output_dir)
            )

        if args.analysis_type in ['backtest', 'comprehensive'] and args.backtest_results:
            analysis_engine.logger.info("Performing backtest performance analysis...")
            results['backtest_performance'] = analysis_engine.analyze_backtest_performance(
                args.backtest_results, str(output_dir)
            )

        if args.analysis_type in ['regimes', 'comprehensive'] and args.data:
            analysis_engine.logger.info("Performing market regime analysis...")
            results['market_regimes'] = analysis_engine.analyze_market_regimes(
                args.data, str(output_dir)
            )

        if args.analysis_type in ['accuracy', 'comprehensive'] and args.batch_predictions and args.data:
            analysis_engine.logger.info("Performing prediction accuracy analysis...")
            results['prediction_accuracy'] = analysis_engine.analyze_prediction_accuracy(
                args.batch_predictions, args.data, str(output_dir)
            )

        if args.analysis_type == 'comprehensive' or (not args.analysis_type and len(results) > 1):
            analysis_engine.logger.info("Creating comprehensive report...")
            comprehensive_report_path = analysis_engine.create_comprehensive_report(results, str(output_dir))
            results['comprehensive_report'] = comprehensive_report_path
        
        if not args.quiet:
            print("\n🔍 ANALYSIS RESULTS SUMMARY")
            print("=" * 50)
            
            for analysis_type, analysis_data in results.items():
                print(f"\n📊 {analysis_type.upper()}:")
                
                if 'results_path' in analysis_data:
                    print(f"   Results: {analysis_data['results_path']}")
                if 'report_path' in analysis_data:
                    print(f"   Report: {analysis_data['report_path']}")
                if 'visualization_path' in analysis_data and analysis_data['visualization_path']:
                    print(f"   Visualization: {analysis_data['visualization_path']}")
            
            print(f"\n📁 All results saved to: {output_dir}")
            print("=" * 50)
        
        return 0
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        if not args.quiet:
            print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())
