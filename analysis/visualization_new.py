"""
Enhanced visualization module with professional candlestick dashboards.
"""
import traceback
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import logging
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.logging import setup_logging


class ProfessionalTradingVisualizer:
    """Professional visualization tools for trading data and predictions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def create_professional_candlestick_dashboard(self, df: pd.DataFrame, predictions: Dict[str, Any],
                                                  start_index: Optional[int] = None, 
                                                  signals: Optional[Dict[str, Any]] = None,
                                                  prediction_context: Optional[Dict[str, Any]] = None) -> str:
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
            if start_index is not None and 0 <= start_index < len(df):
                historical_data = df.iloc[max(0, start_index - 100):start_index + 1]
                forecast_start_time = df.index[start_index]
                forecast_label = f"Forecast from {forecast_start_time.strftime('%Y-%m-%d %H:%M')}"
                actual_data_full = df.iloc[start_index + 1:].copy() if start_index + 1 < len(df) else None
            else:
                historical_data = df.tail(100)
                forecast_start_time = df.index[-1]
                forecast_label = "Latest Forecast"
                actual_data_full = None

            forecast_records = self._extract_ohlc_predictions(predictions)
            forecast_df = self._build_forecast_dataframe(forecast_records, forecast_start_time, df.index)
            actual_data = self._prepare_actual_data(
                actual_data_full,
                len(forecast_df),
                forecast_start_time,
                df.index
            )
            has_actual_data = actual_data is not None and not actual_data.empty

            subplot_titles = [
                '📊 Historical + Forecast Candles',
                '📈 Historical + Actual Candles' if has_actual_data else '📈 Historical + Actual Candles (Unavailable)',
                '💹 Close Price Comparison',
                '🎯 Prediction Accuracy'
            ]

            fig = make_subplots(
                rows=2,
                cols=2,
                subplot_titles=subplot_titles,
                specs=[
                    [{'secondary_y': False}, {'secondary_y': False}],
                    [{'secondary_y': False}, {'secondary_y': False}]
                ],
                vertical_spacing=0.12,
                horizontal_spacing=0.08
            )

            self._add_historical_forecast_candlesticks(
                fig,
                historical_data,
                forecast_df,
                row=1,
                col=1,
                split_time=forecast_start_time
            )

            if has_actual_data:
                self._add_historical_actual_candlesticks(
                    fig,
                    historical_data,
                    actual_data,
                    row=1,
                    col=2,
                    split_time=forecast_start_time
                )
            else:
                self._add_empty_panel_message(
                    fig,
                    'Actual market data is not available for this forecast horizon.',
                    row=1,
                    col=2
                )

            self._add_close_price_comparison(
                fig,
                historical_data,
                forecast_df,
                actual_data,
                forecast_start_time,
                row=2,
                col=1
            )

            self._add_prediction_accuracy_analysis(
                fig,
                forecast_df,
                actual_data,
                row=2,
                col=2
            )

            fig.update_layout(
                title=f"🚀 Professional XAU/USD Trading Dashboard<br><sub>{forecast_label}</sub>",
                height=1000,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="right", x=1),
                template="plotly_white",
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="Arial, sans-serif", size=12),
                margin=dict(l=60, r=40, t=90, b=60)
            )
            
            # Professional styling
            fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.08)', showline=True, linecolor='rgba(0,0,0,0.2)')
            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.08)', showline=True, linecolor='rgba(0,0,0,0.2)', ticksuffix='')
            
            # Add professional annotation
            fig.add_annotation(
                text="💡 Professional XAU/USD Trading System - Enhanced Visualization<br>"
                     f"📊 Data Points: {len(historical_data)} | "
                     f"📅 Period: {historical_data.index[0].strftime('%Y-%m-%d')} to {historical_data.index[-1].strftime('%Y-%m-%d')}",
                xref="paper", yref="paper",
                x=0.5, y=-0.08,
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
    
    def _extract_ohlc_predictions(self, predictions: Dict[str, Any]) -> list[Dict[str, Any]]:
        if not isinstance(predictions, dict):
            return []

        if 'ohlc' in predictions and isinstance(predictions['ohlc'], dict):
            return predictions['ohlc'].get('predictions', []) or []

        if 'predictions' in predictions and isinstance(predictions['predictions'], dict):
            ohlc_block = predictions['predictions'].get('ohlc', {})
            if isinstance(ohlc_block, dict):
                return ohlc_block.get('predictions', []) or []

        return []

    def _build_forecast_dataframe(
        self,
        forecast_records: list[Dict[str, Any]],
        forecast_start_time: pd.Timestamp,
        reference_index: pd.Index
    ) -> pd.DataFrame:
        if not forecast_records:
            return pd.DataFrame(columns=['open', 'high', 'low', 'close'])

        rows = []
        for record in forecast_records:
            try:
                open_val = float(record.get('open', record.get('predicted_price', np.nan)))
                high_val = float(record.get('high', record.get('predicted_price', np.nan)))
                low_val = float(record.get('low', record.get('predicted_price', np.nan)))
                close_val = float(record.get('close', record.get('predicted_price', np.nan)))

                if any(np.isnan([open_val, high_val, low_val, close_val])):
                    continue

                high_val = max(high_val, open_val, close_val)
                low_val = min(low_val, open_val, close_val)

                rows.append(
                    {
                        'open': open_val,
                        'high': high_val,
                        'low': low_val,
                        'close': close_val
                    }
                )
            except (TypeError, ValueError):
                continue

        if not rows:
            return pd.DataFrame(columns=['open', 'high', 'low', 'close'])

        index = self._generate_aligned_index(reference_index, forecast_start_time, len(rows))
        return pd.DataFrame(rows, index=index)

    def _prepare_actual_data(
        self,
        actual_data: Optional[pd.DataFrame],
        forecast_len: int,
        forecast_start_time: pd.Timestamp,
        reference_index: pd.Index
    ) -> Optional[pd.DataFrame]:
        if actual_data is None or forecast_len == 0:
            return None

        required_cols = ['open', 'high', 'low', 'close']
        if not set(required_cols).issubset(actual_data.columns):
            return None

        subset = actual_data.loc[:, required_cols].copy()
        subset = subset[subset.index >= forecast_start_time]
        subset = subset.head(forecast_len)

        subset.dropna(inplace=True)
        if subset.empty:
            return None

        subset.index = self._generate_aligned_index(reference_index, forecast_start_time, len(subset))
        return subset

    def _add_empty_panel_message(self, fig: go.Figure, message: str, *, row: int, col: int) -> None:
        fig.add_annotation(
            text=f"📭 {message}",
            xref=f"x{row}{col}" if row != 1 or col != 1 else "paper",
            yref=f"y{row}{col}" if row != 1 or col != 1 else "paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="gray", size=13),
            align="center",
            row=row,
            col=col
        )

    def _add_professional_candlesticks(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int, *, show_ma: bool = True) -> None:
        try:
            fig.add_trace(
                go.Candlestick(
                    x=df.index,
                    open=df['open'],
                    high=df['high'],
                    low=df['low'],
                    close=df['close'],
                    increasing_line_color='#1f77b4',
                    decreasing_line_color='#d62728',
                    increasing_fillcolor='rgba(31,119,180,0.15)',
                    decreasing_fillcolor='rgba(214,39,40,0.15)',
                    line=dict(width=1.6),
                    name='Historical'
                ),
                row=row,
                col=col
            )

            if show_ma and 'sma_20' in df and not df['sma_20'].isna().all():
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df['sma_20'],
                        name='SMA 20',
                        line=dict(color='#ff7f0e', width=1.6)
                    ),
                    row=row,
                    col=col
                )

        except Exception as exc:
            self.logger.warning(f"Failed to add professional candlesticks: {exc}")

    def _add_forecast_candlesticks(self, fig: go.Figure, forecast_df: pd.DataFrame, *, row: int, col: int,
                                   split_time: pd.Timestamp) -> None:
        if forecast_df.empty:
            return

        try:
            fig.add_trace(
                go.Candlestick(
                    x=forecast_df.index,
                    open=forecast_df['open'],
                    high=forecast_df['high'],
                    low=forecast_df['low'],
                    close=forecast_df['close'],
                    increasing_line_color='#2ca02c',
                    decreasing_line_color='#ff6347',
                    increasing_fillcolor='rgba(46,160,46,0.3)',
                    decreasing_fillcolor='rgba(255,99,71,0.3)',
                    line=dict(width=1.8),
                    name='Forecast'
                ),
                row=row,
                col=col
            )

            fig.add_vline(
                x=split_time,
                line_dash='dot',
                line_color='#2ca02c',
                row=row,
                col=col
            )
        except Exception as exc:
            self.logger.warning(f"Failed to add forecast candlesticks: {exc}")

    def _add_actual_candlesticks(self, fig: go.Figure, actual_df: Optional[pd.DataFrame], *, row: int, col: int,
                                 split_time: pd.Timestamp) -> None:
        if actual_df is None or actual_df.empty:
            return

        try:
            fig.add_trace(
                go.Candlestick(
                    x=actual_df.index,
                    open=actual_df['open'],
                    high=actual_df['high'],
                    low=actual_df['low'],
                    close=actual_df['close'],
                    increasing_line_color='#ffa500',
                    decreasing_line_color='#8b0000',
                    increasing_fillcolor='rgba(255,165,0,0.3)',
                    decreasing_fillcolor='rgba(139,0,0,0.3)',
                    line=dict(width=1.8),
                    name='Actual'
                ),
                row=row,
                col=col
            )

            fig.add_vline(
                x=split_time,
                line_dash='dot',
                line_color='#ff7f0e',
                row=row,
                col=col
            )
        except Exception as exc:
            self.logger.warning(f"Failed to add actual candlesticks: {exc}")
    
    def _add_volume_profile(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add professional volume profile."""
        try:
            if 'volume' not in df.columns:
                return
            
            # Volume bars with color coding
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
            
            # Volume moving average if enough data
            if len(df) >= 20:
                volume_ma = df['volume'].rolling(window=20).mean()
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=volume_ma,
                        name='Volume MA(20)',
                        line=dict(color='black', width=2, dash='dash'),
                        opacity=0.8
                    ),
                    row=row, col=col
                )
                
        except Exception as e:
            self.logger.warning(f"Failed to add volume profile: {e}")
    
    def _add_technical_indicators(self, fig: go.Figure, df: pd.DataFrame, row: int, col: int) -> None:
        """Add technical indicators."""
        try:
            # RSI if available
            if 'rsi' in df.columns and not df['rsi'].isna().all():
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
            else:
                # Alternative: Price momentum
                if len(df) >= 10:
                    momentum = df['close'].pct_change(10) * 100
                    fig.add_trace(
                        go.Scatter(
                            x=df.index,
                            y=momentum,
                            name='Price Momentum (10)',
                            line=dict(color='teal', width=2),
                            fill='tozeroy',
                            fillcolor='rgba(0,128,128,0.1)',
                            hovertemplate='<b>%{x}</b><br>Momentum: %{y:.2f}%<extra></extra>'
                        ),
                        row=row, col=col
                    )
                    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.7, row=row, col=col)
                
        except Exception as e:
            self.logger.warning(f"Failed to add technical indicators: {e}")
    
    def _add_signal_analysis(self, fig: go.Figure, signals: Optional[Dict[str, Any]], 
                            predictions: Dict[str, Any], row: int, col: int) -> None:
        """Add signal strength analysis."""
        try:
            if signals and 'primary_signal' in signals:
                signal = signals['primary_signal']
                confidence = signal.get('confidence', 0)
                action = signal.get('action', 'NO_SIGNAL')
                
                # Signal strength meter
                strength_level = min(confidence * 100, 100)
                colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
                color_index = min(int(strength_level / 20), 4)
                
                fig.add_trace(
                    go.Bar(
                        x=['Signal Strength'],
                        y=[strength_level],
                        name='Signal Confidence',
                        marker_color=colors[color_index],
                        hovertemplate=f'Signal: {action}<br>Confidence: {confidence:.2%}<br>' +
                                     f'Strength: {strength_level:.1f}%<extra></extra>'
                    ),
                    row=row, col=col
                )
            else:
                # Show general confidence if available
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
                            name=f'Overall Confidence: {conf:.2%}',
                            hovertemplate=f'Confidence: {conf:.2%}<extra></extra>'
                        ),
                        row=row, col=col
                    )
                else:
                    # No signal data available
                    fig.add_annotation(
                        text="📊 No signal data available",
                        xref="paper", yref="paper",
                        x=0.5, y=0.5,
                        showarrow=False,
                        font=dict(color="gray", size=14),
                        row=row, col=col
                    )
                
        except Exception as e:
            self.logger.warning(f"Failed to add signal analysis: {e}")
    
    def _add_historical_forecast_candlesticks(
        self,
        fig: go.Figure,
        historical_df: pd.DataFrame,
        forecast_df: pd.DataFrame,
        *,
        row: int,
        col: int,
        split_time: pd.Timestamp
    ) -> None:
        try:
            self._add_professional_candlesticks(fig, historical_df, row=row, col=col)
            self._add_forecast_candlesticks(fig, forecast_df, row=row, col=col, split_time=split_time)
        except Exception as exc:
            self.logger.warning(f"Failed to add historical+forecast candlesticks: {exc}")

    def _add_historical_actual_candlesticks(
        self,
        fig: go.Figure,
        historical_df: pd.DataFrame,
        actual_df: Optional[pd.DataFrame],
        *,
        row: int,
        col: int,
        split_time: pd.Timestamp
    ) -> None:
        if actual_df is None or actual_df.empty:
            return

        try:
            self._add_professional_candlesticks(fig, historical_df, row=row, col=col)
            self._add_actual_candlesticks(fig, actual_df, row=row, col=col, split_time=split_time)
        except Exception as exc:
            self.logger.warning(f"Failed to add historical+actual candlesticks: {exc}")

    def _generate_aligned_index(self, reference_index: pd.Index, start_time: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
        """Generate a datetime index aligned to inferred frequency after start_time."""
        try:
            freq = pd.infer_freq(reference_index)
            if freq is None:
                # Fallback to 15 minutes for XAU/USD 15m
                freq = self.config['features'].get('base_timeframe', '15min')
            # Start from the next period after start_time
            # Use pandas offset to avoid integer arithmetic with Timestamp
            offset = pd.tseries.frequencies.to_offset(freq)
            start = start_time + offset
            return pd.date_range(start=start, periods=periods, freq=freq)
        except Exception:
            # Last resort fallback
            freq = self.config['features'].get('base_timeframe', '15min')
            timeframe = self._parse_timeframe_to_minutes(freq)
            return pd.date_range(start=start_time + pd.Timedelta(minutes=timeframe), periods=periods, freq=freq)

    def _parse_timeframe_to_minutes(self, timeframe: str) -> int:
        """Parse timeframe string to minutes."""
        timeframe_map = {
            '1min': 1, '5min': 5, '15min': 15, '30min': 30,
            '1H': 60, '1h': 60, '4H': 240, '4h': 240,
            '1D': 1440
        }
        return timeframe_map.get(timeframe, 15)
    
    def _add_close_price_comparison(
        self,
        fig: go.Figure,
        historical_data: pd.DataFrame,
        forecast_df: pd.DataFrame,
        actual_df: Optional[pd.DataFrame],
        forecast_start_time: pd.Timestamp,
        *,
        row: int,
        col: int
    ) -> None:
        try:
            fig.add_trace(
                go.Scatter(
                    x=historical_data.index,
                    y=historical_data['close'],
                    mode='lines',
                    line=dict(color='#4b77be', width=2.2),
                    name='Historical Close'
                ),
                row=row,
                col=col
            )

            if not forecast_df.empty:
                fig.add_trace(
                    go.Scatter(
                        x=forecast_df.index,
                        y=forecast_df['close'],
                        mode='lines+markers',
                        line=dict(color='#27ae60', width=2.6, dash='dot'),
                        marker=dict(size=7, color='#27ae60', symbol='circle-open'),
                        name='Forecast Close'
                    ),
                    row=row,
                    col=col
                )

            if actual_df is not None and not actual_df.empty:
                combined_actual = pd.concat([historical_data.iloc[[-1]], actual_df])
                fig.add_trace(
                    go.Scatter(
                        x=combined_actual.index,
                        y=combined_actual['close'],
                        mode='lines+markers',
                        line=dict(color='#c0392b', width=2.6),
                        marker=dict(size=7, color='#c0392b', symbol='diamond-open'),
                        name='Actual Close'
                    ),
                    row=row,
                    col=col
                )

            fig.add_vline(
                x=forecast_start_time,
                line_dash='dot',
                line_color='#2ca02c',
                row=row,
                col=col
            )
        except Exception as exc:
            self.logger.warning(f"Failed to add close price comparison: {exc}")
    
    def _add_close_price_forecast(self, fig: go.Figure, historical_data: pd.DataFrame, 
                                predictions: Dict[str, Any], forecast_start_time: pd.Timestamp, 
                                row: int, col: int) -> None:
        """Add close price forecast line chart (when no actual data)."""
        try:
            # Historical close prices
            fig.add_trace(
                go.Scatter(
                    x=historical_data.index,
                    y=historical_data['close'],
                    mode='lines',
                    line=dict(color='#2E86C1', width=2),
                    name='📊 Historical Close'
                ),
                row=row, col=col
            )
            
            # Forecasted close prices
            if predictions and 'predictions' in predictions and 'ohlc' in predictions['predictions']:
                ohlc_predictions = predictions['predictions']['ohlc']['predictions']
                forecast_timestamps = []
                forecast_closes = []
                
                current_time = forecast_start_time
                for pred in ohlc_predictions:
                    timestamp = current_time + pd.Timedelta(minutes=self._parse_timeframe_to_minutes(self.config['features'].get('base_timeframe', '15min')) * (len(forecast_timestamps) + 1))
                    forecast_timestamps.append(timestamp)
                    forecast_closes.append(float(pred.get('close', 0)))
                
                fig.add_trace(
                    go.Scatter(
                        x=forecast_timestamps,
                        y=forecast_closes,
                        mode='lines+markers',
                        line=dict(color='#32CD32', width=3, dash='dash'),
                        marker=dict(size=8, color='#32CD32'),
                        name='🔮 Forecasted Close'
                    ),
                    row=row, col=col
                )
                
            # Add forecast separation line
            fig.add_vline(
                x=forecast_start_time,
                line_dash="solid",
                line_color="red",
                opacity=0.8,
                row=row, col=col
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to add close price forecast: {e}")
    
    def _add_prediction_accuracy_analysis(
        self,
        fig: go.Figure,
        forecast_df: pd.DataFrame,
        actual_df: Optional[pd.DataFrame],
        *,
        row: int,
        col: int
    ) -> None:
        try:
            if actual_df is None or actual_df.empty or forecast_df.empty:
                self._add_empty_panel_message(
                    fig,
                    'Not enough data to compute accuracy metrics.',
                    row=row,
                    col=col
                )
                return

            aligned = forecast_df.join(actual_df, how='inner', lsuffix='_forecast', rsuffix='_actual')
            if aligned.empty:
                self._add_empty_panel_message(
                    fig,
                    'No overlapping timestamps for forecast and actual data.',
                    row=row,
                    col=col
                )
                return

            forecast_close = aligned['close_forecast'].to_numpy()
            actual_close = aligned['close_actual'].to_numpy()

            errors = actual_close - forecast_close
            abs_errors = np.abs(errors)
            with np.errstate(divide='ignore', invalid='ignore'):
                mape = np.nanmean(np.abs(errors) / np.maximum(np.abs(actual_close), 1e-9)) * 100
            mae = np.nanmean(abs_errors)
            rmse = np.sqrt(np.nanmean(errors ** 2))

            fig.add_trace(
                go.Scatter(
                    x=forecast_close,
                    y=actual_close,
                    mode='markers',
                    marker=dict(size=9, color='#34495e', line=dict(width=1, color='white')),
                    name='Forecast vs Actual'
                ),
                row=row,
                col=col
            )

            min_val = min(np.min(forecast_close), np.min(actual_close))
            max_val = max(np.max(forecast_close), np.max(actual_close))
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    line=dict(color='#e74c3c', dash='dash'),
                    name='Perfect Fit'
                ),
                row=row,
                col=col
            )

            summary = (
                f"<b>Accuracy Metrics</b><br>"
                f"MAE: {mae:.2f}<br>"
                f"RMSE: {rmse:.2f}<br>"
                f"MAPE: {mape:.2f}%"
            )

            fig.add_annotation(
                text=summary,
                xref=f"x{row}{col}" if row != 1 or col != 1 else "paper",
                yref=f"y{row}{col}" if row != 1 or col != 1 else "paper",
                x=0.02,
                y=0.98,
                align='left',
                showarrow=False,
                bordercolor='rgba(52,73,94,0.6)',
                borderwidth=1,
                bgcolor='rgba(255,255,255,0.85)',
                font=dict(size=11),
                row=row,
                col=col
            )
        except Exception as exc:
            self.logger.warning(f"Failed to add accuracy analysis: {exc}")
            self._add_empty_panel_message(
                fig,
                'Error while computing accuracy metrics.',
                row=row,
                col=col
            )
