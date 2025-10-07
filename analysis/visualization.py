"""
Analysis and visualization tools for the trading system.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import logging
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from utils.logging import setup_logging


class TradingVisualizer:
    """Visualization tools for trading data and predictions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def plot_price_prediction(self, actual_prices: np.ndarray, predicted_prices: np.ndarray,
                            timestamps: pd.DatetimeIndex, save_path: Optional[str] = None) -> None:
        """Plot actual vs predicted prices."""
        fig, ax = plt.subplots(figsize=(15, 8))

        ax.plot(timestamps[:len(actual_prices)], actual_prices, label='Actual', alpha=0.8)
        ax.plot(timestamps[:len(predicted_prices)], predicted_prices, label='Predicted', alpha=0.8)

        ax.set_title('Price Prediction Comparison')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved price prediction plot to {save_path}")

        plt.show()

    def plot_trading_signals(self, df: pd.DataFrame, signals: List[Dict[str, Any]],
                           save_path: Optional[str] = None) -> None:
        """Plot trading signals on price chart."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

        # Price chart
        ax1.plot(df.index, df['close'], alpha=0.8)
        ax1.set_title('Price with Trading Signals')
        ax1.set_ylabel('Price')
        ax1.grid(True, alpha=0.3)

        # Volume chart
        if 'volume' in df.columns:
            ax2.bar(df.index, df['volume'], alpha=0.6)
            ax2.set_title('Volume')
            ax2.set_ylabel('Volume')

        # Add signals
        buy_signals = [s for s in signals if s['signal'] == 'BUY']
        sell_signals = [s for s in signals if s['signal'] == 'SELL']

        if buy_signals:
            buy_times = [pd.to_datetime(s['timestamp']) for s in buy_signals]
            buy_prices = [s['entry_price'] for s in buy_signals]
            ax1.scatter(buy_times, buy_prices, color='green', marker='^', s=100, label='BUY')

        if sell_signals:
            sell_times = [pd.to_datetime(s['timestamp']) for s in sell_signals]
            sell_prices = [s['entry_price'] for s in sell_signals]
            ax1.scatter(sell_times, sell_prices, color='red', marker='v', s=100, label='SELL')

        ax1.legend()
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved trading signals plot to {save_path}")

        plt.show()

    def plot_performance_metrics(self, portfolio_values: np.ndarray, timestamps: pd.DatetimeIndex,
                               save_path: Optional[str] = None) -> None:
        """Plot portfolio performance metrics."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Portfolio value
        ax1.plot(timestamps, portfolio_values)
        ax1.set_title('Portfolio Value')
        ax1.set_ylabel('Value ($)')
        ax1.grid(True, alpha=0.3)

        # Daily returns
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        ax2.hist(returns, bins=50, alpha=0.7)
        ax2.set_title('Daily Returns Distribution')
        ax2.set_xlabel('Return')
        ax2.set_ylabel('Frequency')

        # Cumulative returns
        cumulative_returns = (portfolio_values / portfolio_values[0] - 1) * 100
        ax3.plot(timestamps, cumulative_returns)
        ax3.set_title('Cumulative Returns (%)')
        ax3.set_ylabel('Return (%)')
        ax3.grid(True, alpha=0.3)

        # Drawdown
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak * 100
        ax4.fill_between(timestamps, drawdown, 0, alpha=0.3, color='red')
        ax4.plot(timestamps, drawdown, color='red')
        ax4.set_title('Drawdown (%)')
        ax4.set_ylabel('Drawdown (%)')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved performance metrics plot to {save_path}")

        plt.show()

    def create_interactive_dashboard(self, df: pd.DataFrame, predictions: Dict[str, Any],
                                   signals: List[Dict[str, Any]]) -> go.Figure:
        """Create interactive dashboard with Plotly - Enhanced for interpretable predictions."""
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Price & Predictions', 'Volume', 'Technical Indicators',
                          'Signal Confidence', 'Prediction Timeline', 'Market Analysis'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}]]
        )

        # Price and predictions with enhanced timestamp support
        fig.add_trace(
            go.Scatter(x=df.index, y=df['close'], name='Historical Price', 
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )

        # Enhanced prediction visualization with proper timestamps
        if 'ohlc' in predictions:
            self._add_prediction_traces(fig, df, predictions['ohlc'])
        elif isinstance(predictions, dict) and 'ohlc_timestamps' in predictions:
            # Handle enhanced prediction format
            self._add_enhanced_prediction_traces(fig, predictions)

        # Volume
        if 'volume' in df.columns:
            fig.add_trace(
                go.Bar(x=df.index, y=df['volume'], name='Volume', marker_color='lightblue'),
                row=1, col=2
            )

        # Technical indicators (simplified)
        if 'sma_20' in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df['sma_20'], name='SMA 20', line=dict(color='orange')),
                row=2, col=1
            )

        if 'rsi_14' in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df['rsi_14'], name='RSI', line=dict(color='purple')),
                row=2, col=1
            )

        # Signal confidence
        if signals:
            signal_times = [pd.to_datetime(s['timestamp']) for s in signals]
            confidences = [s['confidence'] for s in signals]
            fig.add_trace(
                go.Scatter(x=signal_times, y=confidences, mode='markers',
                          name='Signal Confidence', marker=dict(size=8)),
                row=2, col=2
            )

        # Update layout
        fig.update_layout(
            height=800,
            title_text="Trading System Dashboard",
            showlegend=True
        )

        return fig
    
    def _add_prediction_traces(self, fig, df: pd.DataFrame, predictions: np.ndarray):
        """Add prediction traces for numpy array format."""
        try:
            pred_timestamps = df.index[-len(predictions):] if len(predictions) <= len(df) else pd.date_range(
                start=df.index[-1], periods=len(predictions), freq=self.config['features'].get('base_timeframe', '15min')
            )
            
            # Predicted prices (Close prices)
            fig.add_trace(
                go.Scatter(
                    x=pred_timestamps, 
                    y=predictions[:, 3] if predictions.ndim > 1 else predictions,
                    name='Predicted Price',
                    line=dict(color='red', dash='dash', width=2),
                    mode='lines+markers',
                    marker=dict(size=6)
                ),
                row=1, col=1
            )
            
            # Prediction range (High-Low)
            if predictions.ndim > 1 and predictions.shape[1] >= 4:
                fig.add_trace(
                    go.Scatter(
                        x=pred_timestamps,
                        y=predictions[:, 1],  # High
                        fill=None,
                        line=dict(color='orange', width=0),
                        showlegend=False,
                        hoverinfo="skip"
                    ),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(
                        x=pred_timestamps,
                        y=predictions[:, 2],  # Low
                        fill='tonexty',
                        line=dict(color='orange', width=0),
                        name='Prediction Range',
                        hoverinfo="skip"
                    ),
                    row=1, col=1
                )
        except Exception as e:
            self.logger.warning(f"Failed to add prediction traces: {e}")
    
    def _add_enhanced_prediction_traces(self, fig, predictions: Dict[str, Any]):
        """Add enhanced prediction traces with interpretable format."""
        try:
            if 'ohlc_timestamps' in predictions and 'ohlc' in predictions:
                timestamps = predictions['ohlc_timestamps']
                ohlc_data = predictions['ohlc']
                
                if len(timestamps) > 0:
                    # Predicted close prices
                    close_prices = ohlc_data[:, 3] if ohlc_data.ndim > 1 else ohlc_data
                    
                    fig.add_trace(
                        go.Scatter(
                            x=timestamps,
                            y=close_prices,
                            name='Predicted Price',
                            line=dict(color='red', dash='dash', width=3),
                            mode='lines+markers',
                            marker=dict(size=8, symbol='diamond'),
                            hovertemplate=self._create_prediction_hover_template()
                        ),
                        row=1, col=1
                    )
                    
                    # Add detailed OHLC candles if enough data
                    self._add_prediction_candlesticks(fig, timestamps, ohlc_data)
            
            # Add prediction timeline analysis
            self._add_prediction_timeline(fig, predictions)
            
        except Exception as e:
            self.logger.warning(f"Failed to add enhanced prediction traces: {e}")
    
    def _add_prediction_candlesticks(self, fig, timestamps: List, ohlc_data: np.ndarray):
        """Add candlestick predictions."""
        try:
            if ohlc_data.ndim > 1 and ohlc_data.shape[1] >= 4:
                # Create candlestick data
                candlestick_data = []
                for i, timestamp in enumerate(timestamps):
                    candlestick_data.append([
                        timestamp,
                        float(ohlc_data[i, 0]),  # Open
                        float(ohlc_data[i, 1]),  # High
                        float(ohlc_data[i, 2]),  # Low
                        float(ohlc_data[i, 3])   # Close
                    ])
                
                fig.add_trace(
                    go.Candlestick(
                        x=[item[0] for item in candlestick_data],
                        open=[item[1] for item in candlestick_data],
                        high=[item[2] for item in candlestick_data],
                        low=[item[3] for item in candlestick_data],
                        close=[item[4] for item in candlestick_data],
                        name='Predicted Candles',
                        increasing_line_color='green',
                        decreasing_line_color='red',
                        opacity=0.7
                    ),
                    row=1, col=1
                )
        except Exception as e:
            self.logger.warning(f"Failed to add prediction candlesticks: {e}")
    
    def _add_prediction_timeline(self, fig, predictions: Dict[str, Any]):
        """Add prediction timeline analysis."""
        try:
            if isinstance(predictions, dict) and 'direction' in predictions:
                direction_data = predictions['direction']
                
                # Create timeline confidence visualization
                timeline_y = []
                timeline_x = []
                timeline_colors = []
                
                if isinstance(direction_data, dict) and 'probabilities' in direction_data:
                    probs = direction_data['probabilities']
                    direction = direction_data.get('prediction', 'UNKNOWN')
                    
                    # Map directions to timeline
                    direction_map = {'UP': 1, 'DOWN': -1, 'SIDEWAYS': 0}
                    y_value = direction_map.get(direction, 0)
                    
                    # Create confidence level based on max probability
                    confidence = max(probs.values()) if probs else 0
                    
                    timeline_y.append(y_value * confidence)
                    timeline_x.append(pd.Timestamp.now())
                    timeline_colors.append('green' if direction == 'UP' else 'red' if direction == 'DOWN' else 'gray')
                    
                    fig.add_trace(
                        go.Scatter(
                            x=timeline_x,
                            y=timeline_y,
                            mode='markers',
                            name=f'Direction: {direction}',
                            marker=dict(
                                size=15,
                                color=timeline_colors,
                                symbol='triangle-up' if direction == 'UP' else 'triangle-down' if direction == 'DOWN' else 'circle'
                            ),
                            text=[f"Confidence: {confidence:.2%}"],
                            hovertemplate=f"{direction} Signal<br>" + 
                                        "Confidence: %{text}<br>" +
                                        "<extra></extra>"
                        ),
                        row=3, col=1
                    )
        except Exception as e:
            self.logger.warning(f"Failed to add prediction timeline: {e}")
    
    def _create_prediction_hover_template(self) -> str:
        """Create detailed hover template for predictions."""
        return (
            "Predicted Price<br>" +
            "Time: %{x}<br>" +
            "Price: $%{y:.2f}<br>" +
            "<extra></extra>"
        )
    
    def create_enhanced_prediction_dashboard(self, df: pd.DataFrame, 
                                           interpretable_results: Dict[str, Any]) -> go.Figure:
        """Create enhanced dashboard specifically for interpretable prediction results."""
        # Create more detailed subplots
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=(
                'Price with Forecast Timeline', 'Volume Analysis',
                'OHLC Predictions Breakdown', 'Technical Indicators',
                'Market Sentiment Analysis', 'Risk Assessment',
                'Prediction Confidence Timeline', 'Trading Signals'
            ),
            specs=[
                [{'secondary_y': False}, {'secondary_y': False}],
                [{'secondary_y': False}, {'secondary_y': False}],
                [{'secondary_y': False}, {'secondary_y': False}],
                [{'secondary_y': False}, {'secondary_y': False}]
            ]
        )
        
        try:
            # Historical price
            fig.add_trace(
                go.Scatter(
                    x=df.index, 
                    y=df['close'], 
                    name='Historical Price',
                    line=dict(color='blue', width=2)
                ),
                row=1, col=1
            )
            
            # Enhanced forecasted prices with timestamps
            predictions = interpretable_results.get('predictions', {})
            if 'ohlc' in predictions and 'predictions' in predictions['ohlc']:
                ohlc_predictions = predictions['ohlc']['predictions']
                
                forecast_times = []
                forecast_prices = []
                price_changes = []
                
                for pred in ohlc_predictions:
                    forecast_times.append(pd.to_datetime(pred['timestamp']))
                    forecast_prices.append(pred['predicted_price'])
                    price_changes.append(pred['price_change_pct'])
                
                if forecast_times and forecast_prices:
                    # Forecasted price line
                    fig.add_trace(
                        go.Scatter(
                            x=forecast_times,
                            y=forecast_prices,
                            name='Forecasted Prices',
                            line=dict(color='red', dash='dash', width=3),
                            mode='lines+markers',
                            marker=dict(size=8, symbol='star'),
                            hovertemplate="<b>Forecast</b><br>" +
                                        "Time: %{x}<br>" +
                                        "Price: $%{y:.2f}<br>" +
                                        "<extra></extra>"
                        ),
                        row=1, col=1
                    )
                    
                    # Price change bars
                    colors = ['green' if change > 0 else 'red' if change < 0 else 'gray' 
                             for change in price_changes]
                    
                    fig.add_trace(
                        go.Bar(
                            x=[f"+{int((t - forecast_times[0]).total_seconds() / 60)}m" for t in forecast_times],
                            y=price_changes,
                            name='Price Changes %',
                            marker_color=colors,
                            hovertemplate="<b>Price Change</b><br>" +
                                        "Time: %{x}<br>" +
                                        "Change: %{y:.2f}%<br>" +
                                        "<extra></extra>"
                        ),
                        row=2, col=1
                    )
            
            # Enhanced signal visualization
            self._add_enhanced_signals(fig, interpretable_results)
            
            # Enhanced confidence analysis
            self._add_enhanced_confidence(fig, interpretable_results)
            
            # Update layout
            fig.update_layout(
                height=1200,
                title_text="Enhanced XAU/USD Trading Dashboard - Interpretable Predictions",
                showlegend=True,
                hovermode='x unified'
            )
            
            return fig
        
        except Exception as e:
            self.logger.error(f"Failed to create enhanced dashboard: {e}")
            return fig
    
    def _add_enhanced_signals(self, fig, interpretable_results: Dict[str, Any]):
        """Add enhanced signal visualization."""
        try:
            signals = interpretable_results.get('trading_signals', {})
            primary_signal = signals.get('primary_signal')
            
            if primary_signal:
                signal_time = pd.Timestamp.now()
                
                fig.add_trace(
                    go.Scatter(
                        x=[signal_time],
                        y=[primary_signal.get('entry_price', 0)],
                        mode='markers',
                        marker=dict(
                            size=15,
                            color='green' if primary_signal.get('signal_type') == 'BUY' else 'red',
                            symbol='triangle-up' if primary_signal.get('signal_type') == 'BUY' else 'triangle-down'
                        ),
                        name=f"{primary_signal.get('signal_type', 'SIGNAL')} @ ${primary_signal.get('entry_price', 0)}",
                        hovertemplate=f"<b>Trading Signal</b><br>" +
                                    f"Action: {primary_signal.get('signal_type', 'UNKNOWN')}<br>" +
                                    f"Entry: ${primary_signal.get('entry_price', 0):.2f}<br>" +
                                    f"Stop Loss: ${primary_signal.get('stop_loss', 0):.2f}<br>" +
                                    f"Take Profit: ${primary_signal.get('take_profit', 0):.2f}<br>" +
                                    f"Confidence: {primary_signal.get('confidence', 0):.1%}<br>" +
                                    "<extra></extra>"
                    ),
                    row=4, col=2
                )
        except Exception as e:
            self.logger.warning(f"Failed to add enhanced signals: {e}")
    
    def _add_enhanced_confidence(self, fig, interpretable_results: Dict[str, Any]):
        """Add enhanced confidence visualization."""
        try:
            confidence_analysis = interpretable_results.get('confidence_analysis', {})
            
            if confidence_analysis:
                overall_conf = confidence_analysis.get('overall_confidence', 0)
                reliability = confidence_analysis.get('reliability_score', 0)
                
                # Confidence timeline
                fig.add_trace(
                    go.Scatter(
                        x=[pd.Timestamp.now()],
                        y=[overall_conf],
                        mode='markers',
                        marker=dict(
                            size=20,
                            color='lightblue',
                            symbol='circle'
                        ),
                        name=f"Overall Confidence: {overall_conf:.1%}",
                        hovertemplate=f"<b>Confidence Analysis</b><br>" +
                                    f"Overall: {overall_conf:.1%}<br>" +
                                    f"Reliability: {reliability:.1%}<br>" +
                                    "<extra></extra>"
                    ),
                    row=4, col=1
                )
        except Exception as e:
            self.logger.warning(f"Failed to add enhanced confidence: {e}")


class ModelAnalyzer:
    """Analyze model performance and predictions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(self.config.get('logging', {}), __name__)

    def analyze_predictions(self, predictions: Dict[str, np.ndarray],
                          targets: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Analyze prediction performance - Configuration-aware."""
        analysis = {}
        
        # Get evaluation configuration
        eval_config = self.config.get('evaluation', {})
        model_configs = self.config.get('models', {})

        # Direction analysis (only if configured)
        if eval_config.get('calculate_direction_metrics', True) and 'direction' in predictions and 'direction' in targets:
            # Handle different prediction formats
            direction_pred = predictions['direction']
            direction_target = targets['direction']
            
            # If predictions are probabilities/logits, take argmax to get class predictions
            if direction_pred.ndim > 1:
                direction_pred = np.argmax(direction_pred, axis=1)
            
            # Ensure targets are 1D
            if direction_target.ndim > 1:
                direction_target = direction_target.flatten()
            
            direction_acc = np.mean(direction_pred == direction_target)
            analysis['direction_accuracy'] = direction_acc

            # Confusion matrix (only if not too large)
            max_classes = eval_config.get('max_confusion_matrix_classes', 10)
            if len(np.unique(direction_target)) <= max_classes:
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(direction_target, direction_pred)
                analysis['confusion_matrix'] = cm.tolist()

        # OHLC analysis (only if configured)
        if eval_config.get('calculate_regression_metrics', True) and 'ohlc' in predictions and 'ohlc' in targets:
            ohlc_pred = predictions['ohlc']
            ohlc_target = targets['ohlc']
            
            # Handle quantile predictions based on model configuration
            if ohlc_pred.ndim == 3:  # Shape: (batch, quantiles, features) or (batch, features, quantiles)
                # Determine quantile configuration from active models
                expected_quantiles = 5  # Default
                for model_name, model_config in model_configs.items():
                    if 'num_quantiles' in model_config:
                        expected_quantiles = model_config['num_quantiles']
                        break
                
                # Find median quantile index
                median_idx = expected_quantiles // 2
                
                # Handle different quantile arrangements
                if ohlc_pred.shape[1] == expected_quantiles:  # (batch, quantiles, features)
                    ohlc_pred = ohlc_pred[:, median_idx, :]
                elif ohlc_pred.shape[2] == expected_quantiles:  # (batch, features, quantiles)
                    ohlc_pred = ohlc_pred[:, :, median_idx]
                else:
                    # Try to infer the correct dimension
                    self.logger.warning(f"Unclear quantile dimension in OHLC predictions: {ohlc_pred.shape}")
                    # Flatten and reshape as fallback
                    ohlc_pred = ohlc_pred.reshape(ohlc_pred.shape[0], -1)
            
            # Ensure shapes match
            if ohlc_pred.shape != ohlc_target.shape:
                shape_warning = eval_config.get('log_shape_warnings', True)
                if shape_warning:
                    self.logger.warning(f"OHLC shape mismatch: pred {ohlc_pred.shape}, target {ohlc_target.shape}")
                
                # Intelligent reshaping based on expected dimensions
                forecast_horizon = self.config.get('data', {}).get('forecast_horizon', 4)
                expected_features = forecast_horizon * 4  # OHLC for each horizon
                
                if ohlc_pred.size == ohlc_target.size:
                    # Same total elements, just reshape
                    target_shape = ohlc_target.shape
                    ohlc_pred = ohlc_pred.reshape(target_shape)
                else:
                    # Different sizes, flatten both for comparison
                    ohlc_pred = ohlc_pred.flatten()
                    ohlc_target = ohlc_target.flatten()
            
            # Calculate metrics only if sizes are compatible
            if ohlc_pred.size == ohlc_target.size:
                ohlc_mae = np.mean(np.abs(ohlc_pred - ohlc_target))
                ohlc_rmse = np.sqrt(np.mean((ohlc_pred - ohlc_target)**2))
                analysis['ohlc_mae'] = float(ohlc_mae)
                analysis['ohlc_rmse'] = float(ohlc_rmse)
            else:
                self.logger.error(f"Cannot compute OHLC metrics: incompatible sizes pred={ohlc_pred.size}, target={ohlc_target.size}")

        # Volatility analysis (only if configured)
        if eval_config.get('calculate_regression_metrics', True) and 'volatility' in predictions and 'volatility' in targets:
            vol_pred = predictions['volatility']
            vol_target = targets['volatility']
            
            # Handle quantile predictions if present
            if vol_pred.ndim > vol_target.ndim:
                # Determine quantile configuration
                expected_quantiles = 5  # Default
                for model_name, model_config in model_configs.items():
                    if 'num_quantiles' in model_config:
                        expected_quantiles = model_config['num_quantiles']
                        break
                
                median_idx = expected_quantiles // 2
                
                if vol_pred.ndim == 3:
                    vol_pred = vol_pred[:, :, median_idx]  # Shape: (batch, features, quantiles) -> (batch, features)
                elif vol_pred.ndim == 2 and vol_target.ndim == 1:
                    vol_pred = vol_pred[:, median_idx]  # Shape: (batch, quantiles) -> (batch,)
            
            # Ensure shapes match
            if vol_pred.shape != vol_target.shape:
                if eval_config.get('log_shape_warnings', True):
                    self.logger.warning(f"Volatility shape mismatch: pred {vol_pred.shape}, target {vol_target.shape}")
                
                # Flatten both to compare if sizes match
                if vol_pred.size == vol_target.size:
                    vol_pred = vol_pred.flatten()
                    vol_target = vol_target.flatten()
            
            # Calculate metrics only if compatible
            if vol_pred.size == vol_target.size:
                volatility_mae = np.mean(np.abs(vol_pred - vol_target))
                volatility_rmse = np.sqrt(np.mean((vol_pred - vol_target)**2))
                analysis['volatility_mae'] = float(volatility_mae)
                analysis['volatility_rmse'] = float(volatility_rmse)
            else:
                self.logger.error(f"Cannot compute volatility metrics: incompatible sizes pred={vol_pred.size}, target={vol_target.size}")

        return analysis

    def generate_report(self, analysis_results: Dict[str, Any], save_path: Optional[str] = None) -> str:
        """Generate analysis report."""
        report = []
        report.append("# Trading System Analysis Report")
        report.append("=" * 50)
        report.append("")

        # Model Performance
        report.append("## Model Performance")
        report.append("-" * 20)

        if 'direction_accuracy' in analysis_results:
            report.append(f"Direction Accuracy: {analysis_results['direction_accuracy']:.4f}")
        if 'ohlc_mae' in analysis_results:
            report.append(f"OHLC MAE: {analysis_results['ohlc_mae']:.6f}")
        if 'volatility_mae' in analysis_results:
            report.append(f"Volatility MAE: {analysis_results['volatility_mae']:.6f}")

        # Confusion Matrix
        if 'confusion_matrix' in analysis_results:
            report.append("")
            report.append("### Confusion Matrix")
            cm = analysis_results['confusion_matrix']
            report.append("```")
            for row in cm:
                report.append(f"{row}")
            report.append("```")

        # Save report
        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            with open(save_path, 'w') as f:
                f.write('\n'.join(report))
            self.logger.info(f"Saved analysis report to {save_path}")

        return '\n'.join(report)


class BacktestAnalyzer:
    """Analyze backtesting results."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def analyze_backtest_results(self, trades: pd.DataFrame, portfolio_values: np.ndarray) -> Dict[str, Any]:
        """Analyze backtesting performance."""
        analysis = {}

        if trades.empty:
            return analysis

        # Basic metrics
        total_trades = len(trades)
        winning_trades = len(trades[trades['pnl'] > 0])
        losing_trades = len(trades[trades['pnl'] <= 0])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        total_pnl = trades['pnl'].sum()
        avg_trade_pnl = trades['pnl'].mean()
        avg_winning_trade = trades[trades['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_losing_trade = trades[trades['pnl'] <= 0]['pnl'].mean() if losing_trades > 0 else 0

        # Risk metrics
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        sharpe_ratio = np.sqrt(252) * np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
        max_drawdown = self._calculate_max_drawdown(portfolio_values)

        analysis = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_trade_pnl': avg_trade_pnl,
            'avg_winning_trade': avg_winning_trade,
            'avg_losing_trade': avg_losing_trade,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'profit_factor': abs(avg_winning_trade * win_rate / (avg_losing_trade * (1 - win_rate))) if avg_losing_trade != 0 else float('inf')
        }

        return analysis

    def _calculate_max_drawdown(self, portfolio_values: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        if len(portfolio_values) < 2:
            return 0.0

        peak = portfolio_values[0]
        max_dd = 0.0

        for value in portfolio_values[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            max_dd = max(max_dd, dd)

        return max_dd

    def generate_backtest_report(self, analysis: Dict[str, Any], save_path: Optional[str] = None) -> str:
        """Generate backtest report."""
        report = []
        report.append("# Backtest Analysis Report")
        report.append("=" * 30)
        report.append("")

        report.append("## Performance Summary")
        report.append("-" * 20)
        report.append(f"Total Trades: {analysis.get('total_trades', 0)}")
        report.append(f"Win Rate: {analysis.get('win_rate', 0):.2%}")
        report.append(f"Total P&L: ${analysis.get('total_pnl', 0):.2f}")
        report.append(f"Average Trade P&L: ${analysis.get('avg_trade_pnl', 0):.2f}")
        report.append(f"Sharpe Ratio: {analysis.get('sharpe_ratio', 0):.2f}")
        report.append(f"Max Drawdown: {analysis.get('max_drawdown', 0):.2%}")
        report.append(f"Profit Factor: {analysis.get('profit_factor', float('inf')):.2f}")

        report.append("")
        report.append("## Trade Analysis")
        report.append("-" * 15)
        report.append(f"Winning Trades: {analysis.get('winning_trades', 0)}")
        report.append(f"Losing Trades: {analysis.get('losing_trades', 0)}")
        report.append(f"Avg Winning Trade: ${analysis.get('avg_winning_trade', 0):.2f}")
        report.append(f"Avg Losing Trade: ${analysis.get('avg_losing_trade', 0):.2f}")

        # Save report
        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            with open(save_path, 'w') as f:
                f.write('\n'.join(report))
            self.logger.info(f"Saved backtest report to {save_path}")

        return '\n'.join(report)
    
    def create_professional_candlestick_dashboard(self, df: pd.DataFrame, predictions: Dict[str, Any],
                                               start_index: Optional[int] = None, 
                                               signals: Optional[Dict[str, Any]] = None) -> str:
        """
        Create professional candlestick dashboard with advanced features.
        
        Args:
            df: DataFrame with OHLCV data
            predictions: Predictions dictionary with OHLC data
            start_index: Optional start index for visualization window
            signals: Optional trading signals
            
        Returns:
            Path to saved HTML dashboard
        """
        try:
            # Determine visualization data based on start_index
            if start_index is not None and 0 <= start_index < len(df):
                # Use specified start_index as last actual point
                historical_data = df.iloc[max(0, start_index-100):start_index]  # Show 100 candles before
                forecast_start_time = df.index[start_index]
                forecast_label = f"Forecast from {df.index[start_index].strftime('%Y-%m-%d %H:%M')}"
            else:
                # Use last available data point
                historical_data = df.tail(100)  # Show last 100 candles
                forecast_start_time = df.index[-1]
                forecast_label = "Latest Forecast"
            
            # Create professional subplots
            fig = make_subplots(
                rows=4, cols=2,
                subplot_titles=[
                    'Professional Candlestick Chart', 'Volume Profile',
                    'Technical Indicators', 'Market Momentum',
                    'Prediction Candlesticks', 'Signal Strength',
                    'Price Change Distribution', 'Confidence Analysis'
                ],
                specs=[
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}]
                ],
                vertical_spacing=0.06,
                horizontal_spacing=0.08
            )
            
            # Row 1: Professional candlestick chart (main plot)
            self._add_professional_candlesticks(fig, historical_data, row=1, col=1)
            
            # Add forecasted candlesticks if available
            if predictions and 'predictions' in predictions:
                self._add_forecast_candlesticks(fig, predictions, forecast_start_time, row=1, col=1)
            
            # Volume profile
            self._add_volume_profile(fig, historical_data, row=1, col=2)
            
            # Technical indicators
            self._add_professional_indicators(fig, historical_data, row=2, col=1)
            
            # Market momentum
            self._add_momentum_analysis(fig, historical_data, row=2, col=2)
            
            # Prediction candlesticks (separate detailed view)
            if predictions and 'predictions' in predictions:
                self._add_detailed_prediction_candles(fig, predictions, row=3, col=1)
            
            # Signal strength analysis
            if signals:
                self._add_signal_strength(fig, signals, row=3, col=2)
            
            # Price change distribution
            self._add_price_distribution(fig, historical_data, row=4, col=1)
            
            # Confidence analysis
            if predictions and 'confidence' in predictions:
                self._add_confidence_analysis(fig, predictions, row=4, col=2)
            
            # Update layout for professional appearance
            fig.update_layout(
                title=f"🚀 Professional XAU/USD Trading Dashboard<br><sub>{forecast_label}</sub>",
                height=1400,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="right", x=1),
                template="plotly_white",
                font=dict(family="Arial, sans-serif", size=12),
                margin=dict(l=50, r=50, t=100, b=50)
            )
            
            # Professional styling
            fig.update_xaxes(
                showgrid=True, gridwidth=1, gridcolor='lightgray',
                showline=True, linewidth=1, linecolor='black'
            )
            fig.update_yaxes(
                showgrid=True, gridwidth=1, gridcolor='lightgray',
                showline=True, linewidth=1, linecolor='black'
            )
            
            # Add professional annotation
            fig.add_annotation(
                text="💡 Professional XAU/USD Trading System - Enhanced Visualization<br>"
                     f"📊 Data Points: {len(historical_data)} | "
                     f"📅 Period: {historical_data.index[0].strftime('%Y-%m-%d')} to {historical_data.index[-1].strftime('%Y-%m-%d')}",
                xref="paper", yref="paper",
                x=0.5, y=-0.15,
                showarrow=False,
                font=dict(color="gray", size=10),
                align="center"
            )
            
            # Save dashboard
            output_dir = Path(self.config.get('output_dir', 'outputs/visualizations'))
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            dashboard_path = output_dir / f"professional_dashboard_{timestamp}.html"
            
            fig.write_html(str(dashboard_path))
            
            self.logger.info(f"🚀 Professional dashboard saved to {dashboard_path}")
            return str(dashboard_path)
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create professional dashboard: {e}")
            raise
    
    def _add_professional_candlesticks(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add professional candlestick chart."""
        try:
            fig.add_trace(
                go.Candlestick(
                    x=df.index,
                    open=df['open'],
                    high=df['high'],
                    low=df['low'],
                    close=df['close'],
                    increasing_line_color='#2E8B57',  # Forest green
                    decreasing_line_color='#DC143C',  # Crimson red
                    increasing_fillcolor='rgba(46,139,87,0.1)',
                    decreasing_fillcolor='rgba(220,20,60,0.1)',
                    line=dict(width=1.5),
                    name='XAU/USD Price',
                    hovertemplate='<b>%{x}</b><br>' +
                                'Open: $%{open}<br>' +
                                'High: $%{high}<br>' +
                                'Low: $%{low}<br>' +
                                'Close: $%{close}</extra></extra>'
                ),
                row=row, col=col
            )
            
            # Add technical overlays
            if 'sma_20' in df.columns and not df['sma_20'].isna().all():
                fig.add_trace(
                    go.Scatter(
                        x=df.index, y=df['sma_20'],
                        name='SMA 20',
                        line=dict(color='orange', width=2, dash='solid'),
                        opacity=0.8
                    ),
                    row=row, col=col
                )
            
            if 'ema_20' in df.columns and not df['ema_20'].isna().all():
                fig.add_trace(
                    go.Scatter(
                        x=df.index, y=df['ema_20'],
                        name='EMA 20',
                        line=dict(color='purple', width=2, dash='dash'),
                        opacity=0.8
                    ),
                    row=row, col=col
                )
            
            # Set x-axis range for better view
            fig.update_xaxes(
                range=[df.index[0], df.index[-1] + pd.Timedelta(hours=2)],
                row=row, col=col
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to add professional candlesticks: {e}")
    
    def _add_forecast_candlesticks(self, fig: go.Figure, predictions: Dict[str, Any], 
                                  forecast_start_time: pd.Timestamp, row: int, col: int) -> None:
        """Add forecasted candlesticks."""
        try:
            if 'predictions' not in predictions or 'ohlc' not in predictions['predictions']:
                return
            
            ohlc_predictions = predictions['predictions']['ohlc']['predictions']
            
            # Generate forecast timestamps
            forecast_timestamps = []
            forecast_open = []
            forecast_high = []
            forecast_low = []
            forecast_close = []
            
            current_time = forecast_start_time
            
            for i, pred in enumerate(ohlc_predictions):
                try:
                    # Calculate timestamp (15-minute intervals)
                    timestamp = current_time + pd.Timedelta(minutes=15 * (i + 1))
                    forecast_timestamps.append(timestamp)
                    
                    # Extract OHLC values
                    open_val = float(pred.get('open', pred.get('predicted_price', 0)))
                    high_val = float(pred.get('high', pred.get('predicted_price', 0)))
                    low_val = float(pred.get('low', pred.get('predicted_price', 0)))
                    close_val = float(pred.get('close', pred.get('predicted_price', 0)))
                    
                    # Ensure OHLC logic (High >= max(O,L,C), Low <= min(O,L,C))
                    high_val = max(high_val, max(open_val, low_val, close_val))
                    low_val = min(low_val, min(open_val, high_val, close_val))
                    
                    forecast_open.append(open_val)
                    forecast_high.append(high_val)
                    forecast_low.append(low_val)
                    forecast_close.append(close_val)
                    
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Skipping malformed prediction {i}: {e}")
                    continue
            
            if forecast_timestamps:
                fig.add_trace(
                    go.Candlestick(
                        x=forecast_timestamps,
                        open=forecast_open,
                        high=forecast_high,
                        low=forecast_low,
                        close=forecast_close,
                        increasing_line_color='#32CD32',  # Lime green for forecasts
                        decreasing_line_color='#FF6347',  # Tomato red for forecasts
                        increasing_fillcolor='rgba(50,205,50,0.4)',
                        decreasing_fillcolor='rgba(255,99,71,0.4)',
                        line=dict(width=2),
                        name='Forecasts',
                        legendgroup='forecasts',
                        hovertemplate='<b>%{x}</b><br>' +
                                    '<span style="color:#32CD32"><b>📈 Forecast</b></span><br>' +
                                    'Open: $%{open}<br>' +
                                    'High: $%{high}<br>' +
                                    'Low: $%{low}<br>' +
                                    'Close: $%{close}<extra></extra>'
                    ),
                    row=row, col=col
                )
                
                # Add forecast separation line
                fig.add_vline(
                    x=forecast_start_time,
                    line_dash="dash",
                    line_color="red",
                    opacity=0.8,
                    annotation_text="Forecast Start",
                    annotation_position="top",
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add forecast candlesticks: {e}")
    
    def _add_volume_profile(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add professional volume profile."""
        try:
            if 'volume' not in df.columns:
                return
            
            # Volume bars
            colors = ['green' if df['close'].iloc[i] >= df['open'].iloc[i] else 'red' 
                     for i in range(len(df))]
            
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df['volume'],
                    name='Volume',
                    marker_color=colors,
                    opacity=0.7,
                    hovertemplate='<b>%{x}</b><br>Volume: %{y:,}<extra></extra>'
                ),
                row=row, col=col
            )
            
            # Volume moving average
            if len(df) >= 20:
                volume_ma = df['volume'].rolling(window=20).mean()
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=volume_ma,
                        name='Volume MA',
                        line=dict(color='black', width=2, dash='dash'),
                        opacity=0.8
                    ),
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add volume profile: {e}")
    
    def _add_professional_indicators(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add professional technical indicators."""
        try:
            # RSI
            if 'rsi' in df.columns and not df['rsi'].isna().all():
                # Create RSI subplot
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df['rsi'],
                        name='RSI',
                        line=dict(color='purple', width=2),
                        hovertemplate='<b>%{x}</b><br>RSI: %{y:.2f}<extra></extra>'
                    ),
                    row=row, col=col
                )
                
                # Add RSI levels
                fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.7, row=row, col=col)
                fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.7, row=row, col=col)
                fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5, row=row, col=col)
            
            # MACD
            if 'macd' in df.columns and 'macd_signal' in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df['macd'],
                        name='MACD',
                        line=dict(color='blue', width=2)
                    ),
                    row=row, col=col
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df['macd_signal'],
                        name='Signal',
                        line=dict(color='red', width=2)
                    ),
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add professional indicators: {e}")
    
    def _add_momentum_analysis(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add momentum analysis."""
        try:
            # Calculate momentum indicators
            if len(df) >= 14:
                # Rate of Change
                roc = ((df['close'] / df['close'].shift(14)) - 1) * 100
                
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=roc,
                        name='ROC 14',
                        line=dict(color='teal', width=2),
                        fill='tozeroy',
                        fillcolor='rgba(0,128,128,0.1)',
                        hovertemplate='<b>%{x}</b><br>ROC: %{y:.2f}%<extra></extra>'
                    ),
                    row=row, col=col
                )
                
                # Zero line
                fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.7, row=row, col=col)
                
        except Exception as e:
            self.logger.warning(f"Failed to add momentum analysis: {e}")
    
    def _add_detailed_prediction_candles(self, fig: go.Figure, predictions: Dict[str, Any], row: int, col: int) -> None:
        """Add detailed prediction candle analysis."""
        try:
            if 'predictions' not in predictions or 'ohlc' not in predictions['predictions']:
                return
            
            ohlc_predictions = predictions['predictions']['ohlc']['predictions']
            
            # Create prediction summary chart
            candles = list(range(1, len(ohlc_predictions) + 1))
            prices = [float(pred.get('predicted_price', 0)) for pred in ohlc_predictions]
            changes = [float(pred.get('price_change_pct', 0)) for pred in ohlc_predictions]
            
            # Color based on price change
            colors = ['green' if change >= 0 else 'red' for change in changes]
            
            fig.add_trace(
                go.Bar(
                    x=candles,
                    y=prices,
                    name='Predicted Prices',
                    marker_color=colors,
                    opacity=0.7,
                    hovertemplate='<b>Candle %{x}</b><br>Price: $%{y}<extra></extra>'
                ),
                row=row, col=col
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to add detailed prediction candles: {e}")
    
    def _add_signal_strength(self, fig: go.Figure, signals: Dict[str, Any], row: int, col: int) -> None:
        """Add signal strength analysis."""
        try:
            if 'primary_signal' in signals:
                signal = signals['primary_signal']
                confidence = signal.get('confidence', 0)
                
                # Signal strength meter
                strength_level = min(confidence * 100, 100)
                colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
                color_index = min(int(strength_level / 20), 4)
                
                fig.add_trace(
                    go.Bar(
                        x=['Signal Strength'],
                        y=[strength_level],
                        name='Signal Strength',
                        marker_color=colors[color_index],
                        hovertemplate=f'Signal: {signal.get("action", "N/A")}<br>' +
                                     f'Confidence: {confidence:.2%}<br>' +
                                     f'Strength: {strength_level:.1f}%<extra></extra>'
                    ),
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add signal strength: {e}")
    
    def _add_price_distribution(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add price change distribution analysis."""
        try:
            if len(df) < 10:
                return
            
            # Calculate returns
            returns = df['close'].pct_change().dropna() * 100
            
            fig.add_trace(
                go.Histogram(
                    x=returns,
                    name='Price Returns (%)',
                    marker_color='steelblue',
                    opacity=0.7,
                    nbinsx=20,
                    hovertemplate='Returns: %{x}%<br>Frequency: %{y}<extra></extra>'
                ),
                row=row, col=col
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to add price distribution: {e}")
    
    def _add_confidence_analysis(self, fig: go.Figure, predictions: Dict[str, Any], row: int, col: int) -> None:
        """Add confidence analysis."""
        try:
            if 'direction' in predictions and 'confidence' in predictions['direction']:
                conf = predictions['direction']['confidence']
                
                fig.add_trace(
                    go.Scatter(
                        x=['Confidence'],
                        y=[conf],
                        mode='markers',
                        marker=dict(
                            size=20,
                            color='darkblue' if conf > 0.6 else 'darkred',
                            symbol='hexagon'
                        ),
                        name=f'Confidence: {conf:.2%}',
                        hovertemplate=f'Confidence: {conf:.2%}<extra></extra>'
                    ),
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add confidence analysis: {e}")
    
    def create_professional_candlestick_dashboard(self, df: pd.DataFrame, predictions: Dict[str, Any],
                                               start_index: Optional[int] = None, 
                                               signals: Optional[Dict[str, Any]] = None) -> str:
        """
        Create professional candlestick dashboard with advanced features.
        
        Args:
            df: DataFrame with OHLCV data
            predictions: Predictions dictionary with OHLC data
            start_index: Optional start index for visualization window
            signals: Optional trading signals
            
        Returns:
            Path to saved HTML dashboard
        """
        try:
            # Determine visualization data based on start_index
            if start_index is not None and 0 <= start_index < len(df):
                # Use specified start_index as last actual point
                historical_data = df.iloc[max(0, start_index-100):start_index]  # Show 100 candles before
                forecast_start_time = df.index[start_index]
                forecast_label = f"Forecast from {df.index[start_index].strftime('%Y-%m-%d %H:%M')}"
            else:
                # Use last available data point
                historical_data = df.tail(100)  # Show last 100 candles
                forecast_start_time = df.index[-1]
                forecast_label = "Latest Forecast"
            
            # Create professional subplots
            fig = make_subplots(
                rows=4, cols=2,
                subplot_titles=[
                    'Professional Candlestick Chart', 'Volume Profile',
                    'Technical Indicators', 'Market Momentum',
                    'Prediction Candlesticks', 'Signal Strength',
                    'Price Change Distribution', 'Confidence Analysis'
                ],
                specs=[
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}]
                ],
                vertical_spacing=0.06,
                horizontal_spacing=0.08
            )
            
            # Row 1: Professional candlestick chart (main plot)
            self._add_professional_candlesticks(fig, historical_data, row=1, col=1)
            
            # Add forecasted candlesticks if available
            if predictions and 'predictions' in predictions:
                self._add_forecast_candlesticks(fig, predictions, forecast_start_time, row=1, col=1)
            
            # Volume profile
            self._add_volume_profile(fig, historical_data, row=1, col=2)
            
            # Technical indicators
            self._add_professional_indicators(fig, historical_data, row=2, col=1)
            
            # Market momentum
            self._add_momentum_analysis(fig, historical_data, row=2, col=2)
            
            # Prediction candlesticks (separate detailed view)
            if predictions and 'predictions' in predictions:
                self._add_detailed_prediction_candles(fig, predictions, row=3, col=1)
            
            # Signal strength analysis
            if signals:
                self._add_signal_strength(fig, signals, row=3, col=2)
            
            # Price change distribution
            self._add_price_distribution(fig, historical_data, row=4, col=1)
            
            # Confidence analysis
            if predictions and 'confidence' in predictions:
                self._add_confidence_analysis(fig, predictions, row=4, col=2)
            
            # Update layout for professional appearance
            fig.update_layout(
                title=f"🚀 Professional XAU/USD Trading Dashboard<br><sub>{forecast_label}</sub>",
                height=1400,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="right", x=1),
                template="plotly_white",
                font=dict(family="Arial, sans-serif", size=12),
                margin=dict(l=50, r=50, t=100, b=50)
            )
            
            # Professional styling
            fig.update_xaxes(
                showgrid=True, gridwidth=1, gridcolor='lightgray',
                showline=True, linewidth=1, linecolor='black'
            )
            fig.update_yaxes(
                showgrid=True, gridwidth=1, gridcolor='lightgray',
                showline=True, linewidth=1, linecolor='black'
            )
            
            # Add professional annotation
            fig.add_annotation(
                text="💡 Professional XAU/USD Trading System - Enhanced Visualization<br>"
                     f"📊 Data Points: {len(historical_data)} | "
                     f"📅 Period: {historical_data.index[0].strftime('%Y-%m-%d')} to {historical_data.index[-1].strftime('%Y-%m-%d')}",
                xref="paper", yref="paper",
                x=0.5, y=-0.15,
                showarrow=False,
                font=dict(color="gray", size=10),
                align="center"
            )
            
            # Save dashboard
            output_dir = Path(self.config.get('output_dir', 'outputs/visualizations'))
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            dashboard_path = output_dir / f"professional_dashboard_{timestamp}.html"
            
            fig.write_html(str(dashboard_path))
            
            self.logger.info(f"🚀 Professional dashboard saved to {dashboard_path}")
            return str(dashboard_path)
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create professional dashboard: {e}")
            raise
