#!/usr/bin/env python3
"""
Enhanced evaluation metrics and backtesting analysis from legacy codebase.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)
from scipy import stats
import warnings
from utils.logging import setup_logging

warnings.filterwarnings('ignore')


# =============================================================================
# Advanced Evaluation Metrics (from legacy)
# =============================================================================

class MetricType(Enum):
    """Types of evaluation metrics."""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    FINANCIAL = "financial"
    RISK = "risk"
    TEMPORAL = "temporal"


@dataclass
class PredictionResult:
    """Structured prediction result."""
    actual: np.ndarray
    predicted: np.ndarray
    confidence: Optional[np.ndarray] = None
    uncertainty: Optional[np.ndarray] = None
    timestamps: Optional[pd.DatetimeIndex] = None


@dataclass
class BacktestResult:
    """Comprehensive backtest results."""
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_duration: float
    portfolio_values: pd.Series
    trade_log: pd.DataFrame


class AdvancedMetricsCalculator:
    """Advanced metrics calculation for financial predictions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def calculate_direction_metrics(self, predictions: PredictionResult) -> Dict[str, float]:
        """Calculate comprehensive direction prediction metrics."""
        y_true = predictions.actual
        y_pred = predictions.predicted
        y_conf = predictions.confidence

        # Basic classification metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        # Additional metrics
        true_positive_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

        # Confidence-based metrics
        confidence_metrics = {}
        if y_conf is not None:
            # Average confidence for correct predictions
            correct_mask = y_true == y_pred
            confidence_metrics['avg_confidence_correct'] = np.mean(y_conf[correct_mask])
            confidence_metrics['avg_confidence_incorrect'] = np.mean(y_conf[~correct_mask])

            # Calibration curve (simplified)
            confidence_bins = np.linspace(0, 1, 11)
            calibration_scores = []
            for i in range(len(confidence_bins) - 1):
                bin_mask = (y_conf >= confidence_bins[i]) & (y_conf < confidence_bins[i + 1])
                if np.sum(bin_mask) > 0:
                    bin_accuracy = np.mean(y_true[bin_mask] == y_pred[bin_mask])
                    calibration_scores.append(bin_accuracy)
                else:
                    calibration_scores.append(0.0)

            confidence_metrics['calibration_score'] = np.mean([
                abs(calibration_scores[i] - (confidence_bins[i] + confidence_bins[i + 1]) / 2)
                for i in range(len(calibration_scores))
            ])

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positive_rate': true_positive_rate,
            'false_positive_rate': false_positive_rate,
            **confidence_metrics
        }

    def calculate_regression_metrics(self, predictions: PredictionResult) -> Dict[str, float]:
        """Calculate comprehensive regression metrics."""
        y_true = predictions.actual
        y_pred = predictions.predicted

        # Basic metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100  # Mean Absolute Percentage Error
        smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true))) * 100  # Symmetric MAPE

        # Direction accuracy for regression (price movement)
        y_true_diff = np.diff(y_true)
        y_pred_diff = np.diff(y_pred)
        direction_accuracy = np.mean((y_true_diff * y_pred_diff) > 0)

        # Quantile-based metrics if uncertainty available
        quantile_metrics = {}
        if predictions.uncertainty is not None:
            # Calculate prediction intervals
            lower_bound = y_pred - 1.96 * predictions.uncertainty
            upper_bound = y_pred + 1.96 * predictions.uncertainty
            coverage = np.mean((y_true >= lower_bound) & (y_true <= upper_bound))
            quantile_metrics['prediction_interval_coverage'] = coverage

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2_score': r2,
            'mape': mape,
            'smape': smape,
            'direction_accuracy': direction_accuracy,
            **quantile_metrics
        }

    def calculate_financial_metrics(self, predictions: PredictionResult,
                                  initial_balance: float = 10000) -> Dict[str, float]:
        """Calculate financial performance metrics."""
        # Simulate trading based on predictions
        returns, portfolio_values = self._simulate_trading(predictions, initial_balance)

        if len(returns) == 0:
            return {'simulated_return': 0.0, 'simulated_sharpe': 0.0}

        # Calculate metrics
        total_return = (portfolio_values[-1] - initial_balance) / initial_balance
        sharpe_ratio = self._calculate_sharpe_ratio(returns)
        max_drawdown = self._calculate_max_drawdown(portfolio_values, initial_balance)
        win_rate = np.mean(returns > 0)

        # Volatility metrics
        volatility = np.std(returns)
        downside_volatility = np.std([r for r in returns if r < 0]) if np.any(returns < 0) else 0

        return {
            'simulated_total_return': total_return,
            'simulated_sharpe_ratio': sharpe_ratio,
            'simulated_max_drawdown': max_drawdown,
            'simulated_win_rate': win_rate,
            'simulated_volatility': volatility,
            'simulated_downside_volatility': downside_volatility
        }

    def _simulate_trading(self, predictions: PredictionResult, initial_balance: float) -> Tuple[List[float], List[float]]:
        """Simulate trading based on predictions."""
        balance = initial_balance
        position = 0
        portfolio_values = [balance]
        returns = []

        for i in range(len(predictions.predicted) - 1):
            current_pred = predictions.predicted[i]
            next_actual = predictions.actual[i + 1]

            # Simple trading logic: buy if predicted up, sell if predicted down
            if current_pred > 0 and position <= 0:  # Buy signal
                # Use 10% of balance per trade
                trade_amount = balance * 0.1
                position = trade_amount / predictions.actual[i]  # Simple position sizing
                balance -= trade_amount
            elif current_pred < 0 and position >= 0:  # Sell signal
                if position > 0:
                    trade_amount = position * predictions.actual[i]
                    balance += trade_amount
                    position = 0

            # Update portfolio value
            current_value = balance + position * predictions.actual[i]
            portfolio_values.append(current_value)

            # Calculate return
            if len(portfolio_values) > 1:
                daily_return = (portfolio_values[-1] - portfolio_values[-2]) / portfolio_values[-2]
                returns.append(daily_return)

        # Close any remaining position
        if position > 0:
            final_value = position * predictions.actual[-1]
            balance += final_value
            portfolio_values[-1] = balance

        return returns, portfolio_values

    def _calculate_sharpe_ratio(self, returns: List[float], risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio."""
        if len(returns) < 30:
            return 0.0

        returns_array = np.array(returns)
        excess_returns = returns_array - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0.0

    def _calculate_max_drawdown(self, portfolio_values: List[float], initial_balance: float) -> float:
        """Calculate maximum drawdown."""
        if len(portfolio_values) < 2:
            return 0.0

        peak = portfolio_values[0]
        max_dd = 0.0

        for value in portfolio_values[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)

        return max_dd


class BacktestAnalyzer:
    """Advanced backtesting analysis system."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def run_backtest(self, signals: List[Dict], price_data: pd.DataFrame,
                    initial_balance: float = 10000) -> BacktestResult:
        """Run comprehensive backtest analysis."""
        # Initialize tracking
        balance = initial_balance
        position = 0
        portfolio_values = [balance]
        trade_log = []
        current_trade = None

        # Process each signal
        for i, signal in enumerate(signals):
            timestamp = signal.get('timestamp')
            signal_type = signal.get('signal_type', 'HOLD')
            confidence = signal.get('confidence', 0.5)
            entry_price = signal.get('entry_price', price_data.loc[timestamp, 'close'])
            stop_loss = signal.get('stop_loss')
            take_profit = signal.get('take_profit')
            position_size = signal.get('position_size', 0)

            # Execute signal
            if signal_type in ['BUY', 'SELL'] and confidence > 0.6:  # Minimum confidence threshold
                # Close existing position if opposite signal
                if current_trade and ((signal_type == 'BUY' and current_trade['type'] == 'SELL') or
                                    (signal_type == 'SELL' and current_trade['type'] == 'BUY')):
                    self._close_trade(current_trade, price_data, timestamp, trade_log, balance, position)
                    balance = current_trade['exit_balance']
                    position = 0

                # Open new position
                if position == 0:
                    current_trade = {
                        'entry_time': timestamp,
                        'type': signal_type,
                        'entry_price': entry_price,
                        'size': position_size,
                        'stop_loss': stop_loss,
                        'take_profit': take_profit,
                        'confidence': confidence
                    }

                    if signal_type == 'BUY':
                        position = position_size
                        balance -= position_size * entry_price
                    else:
                        position = -position_size
                        balance += position_size * entry_price

            # Check for exit conditions
            if current_trade and self._check_exit_conditions(current_trade, price_data, timestamp):
                self._close_trade(current_trade, price_data, timestamp, trade_log, balance, position)
                balance = current_trade['exit_balance']
                position = 0
                current_trade = None

            # Update portfolio value
            if timestamp in price_data.index:
                current_price = price_data.loc[timestamp, 'close']
                portfolio_value = balance + position * current_price
                portfolio_values.append(portfolio_value)

        # Close any remaining position at the end
        if current_trade:
            final_timestamp = price_data.index[-1]
            self._close_trade(current_trade, price_data, final_timestamp, trade_log, balance, position)
            balance = current_trade['exit_balance']
            position = 0
            portfolio_value = balance
            portfolio_values.append(portfolio_value)

        # Calculate metrics
        total_return = (balance - initial_balance) / initial_balance
        sharpe_ratio = self._calculate_sharpe_ratio(portfolio_values, initial_balance)
        max_drawdown = self._calculate_max_drawdown(portfolio_values, initial_balance)
        win_rate = len([t for t in trade_log if t['pnl'] > 0]) / len(trade_log) if trade_log else 0
        profit_factor = abs(sum(t['pnl'] for t in trade_log if t['pnl'] > 0)) / abs(sum(t['pnl'] for t in trade_log if t['pnl'] < 0)) if any(t['pnl'] < 0 for t in trade_log) else float('inf')

        return BacktestResult(
            total_return=total_return,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            profit_factor=profit_factor,
            total_trades=len(trade_log),
            avg_trade_duration=np.mean([(t['exit_time'] - t['entry_time']).days for t in trade_log]) if trade_log else 0,
            portfolio_values=pd.Series(portfolio_values, index=price_data.index[:len(portfolio_values)]),
            trade_log=pd.DataFrame(trade_log)
        )

    def _check_exit_conditions(self, trade: Dict, price_data: pd.DataFrame, timestamp: pd.Timestamp) -> bool:
        """Check if trade should be closed based on stop loss/take profit."""
        if timestamp not in price_data.index:
            return False

        current_price = price_data.loc[timestamp, 'close']

        if trade['type'] == 'BUY':
            if current_price <= trade['stop_loss'] or current_price >= trade['take_profit']:
                return True
        else:  # SELL
            if current_price >= trade['stop_loss'] or current_price <= trade['take_profit']:
                return True

        return False

    def _close_trade(self, trade: Dict, price_data: pd.DataFrame, exit_timestamp: pd.Timestamp,
                    trade_log: List[Dict], balance: float, position: float):
        """Close trade and update tracking."""
        if exit_timestamp not in price_data.index:
            return

        exit_price = price_data.loc[exit_timestamp, 'close']

        if trade['type'] == 'BUY':
            pnl = position * (exit_price - trade['entry_price'])
        else:
            pnl = position * (trade['entry_price'] - exit_price)

        exit_balance = balance + position * exit_price

        trade_log.append({
            'entry_time': trade['entry_time'],
            'exit_time': exit_timestamp,
            'type': trade['type'],
            'entry_price': trade['entry_price'],
            'exit_price': exit_price,
            'size': abs(position),
            'pnl': pnl,
            'pnl_pct': (pnl / (abs(position) * trade['entry_price'])) * 100,
            'confidence': trade['confidence']
        })

    def _calculate_sharpe_ratio(self, portfolio_values: List[float], initial_balance: float) -> float:
        """Calculate Sharpe ratio for backtest."""
        if len(portfolio_values) < 30:
            return 0.0

        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        excess_returns = returns - 0.02 / 252  # Daily risk-free rate
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0.0

    def _calculate_max_drawdown(self, portfolio_values: List[float], initial_balance: float) -> float:
        """Calculate maximum drawdown for backtest."""
        if len(portfolio_values) < 2:
            return 0.0

        peak = portfolio_values[0]
        max_dd = 0.0

        for value in portfolio_values[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)

        return max_dd


class UncertaintyAnalyzer:
    """Advanced uncertainty quantification analysis."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def analyze_prediction_uncertainty(self, predictions: PredictionResult) -> Dict[str, float]:
        """Analyze prediction uncertainty characteristics."""
        if predictions.uncertainty is None:
            return {'uncertainty_available': False}

        uncertainty = predictions.uncertainty

        # Basic statistics
        mean_uncertainty = np.mean(uncertainty)
        std_uncertainty = np.std(uncertainty)
        median_uncertainty = np.median(uncertainty)

        # Uncertainty distribution
        uncertainty_range = np.max(uncertainty) - np.min(uncertainty)
        uncertainty_skew = stats.skew(uncertainty)
        uncertainty_kurtosis = stats.kurtosis(uncertainty)

        # Calibration analysis
        if predictions.confidence is not None:
            calibration_score = self._calculate_calibration_score(
                predictions.predicted, predictions.actual, predictions.uncertainty
            )
        else:
            calibration_score = None

        return {
            'uncertainty_available': True,
            'mean_uncertainty': mean_uncertainty,
            'std_uncertainty': std_uncertainty,
            'median_uncertainty': median_uncertainty,
            'uncertainty_range': uncertainty_range,
            'uncertainty_skew': uncertainty_skew,
            'uncertainty_kurtosis': uncertainty_kurtosis,
            'calibration_score': calibration_score
        }

    def _calculate_calibration_score(self, predictions: np.ndarray, actuals: np.ndarray,
                                   uncertainties: np.ndarray) -> float:
        """Calculate how well uncertainty estimates match actual errors."""
        errors = np.abs(predictions - actuals)
        normalized_errors = errors / (np.max(errors) + 1e-6)

        # Correlation between uncertainty and error
        correlation = np.corrcoef(uncertainties, normalized_errors)[0, 1]

        return correlation

    def evaluate_uncertainty_quality(self, predictions: PredictionResult) -> Dict[str, float]:
        """Evaluate the quality of uncertainty estimates."""
        if predictions.uncertainty is None:
            return {'uncertainty_quality': 0.0}

        # Test if higher uncertainty corresponds to higher error
        errors = np.abs(predictions.predicted - predictions.actual)
        uncertainties = predictions.uncertainty

        # Spearman correlation (monotonic relationship)
        spearman_corr = stats.spearmanr(uncertainties, errors)[0]

        # Test calibration with prediction intervals
        if predictions.uncertainty is not None:
            # Create 95% prediction intervals
            lower_bound = predictions.predicted - 1.96 * predictions.uncertainty
            upper_bound = predictions.predicted + 1.96 * predictions.uncertainty
            coverage = np.mean((predictions.actual >= lower_bound) & (predictions.actual <= upper_bound))

            # Ideal coverage should be 0.95
            calibration_error = abs(coverage - 0.95)
        else:
            coverage = 0.0
            calibration_error = 1.0

        return {
            'uncertainty_quality': spearman_corr,
            'prediction_interval_coverage': coverage,
            'calibration_error': calibration_error
        }


class StatisticalTester:
    """Advanced statistical testing for model evaluation."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

    def run_statistical_tests(self, predictions: PredictionResult) -> Dict[str, float]:
        """Run comprehensive statistical tests."""
        results = {}

        # Diebold-Mariano test for predictive accuracy
        dm_test = self._diebold_mariano_test(predictions.predicted, predictions.actual)
        results['diebold_mariano_test'] = dm_test

        # Ljung-Box test for autocorrelation in residuals
        residuals = predictions.predicted - predictions.actual
        ljung_box = self._ljung_box_test(residuals)
        results['ljung_box_test'] = ljung_box

        # Jarque-Bera test for normality of residuals
        jarque_bera = self._jarque_bera_test(residuals)
        results['jarque_bera_test'] = jarque_bera

        # Durbin-Watson test for autocorrelation
        durbin_watson = self._durbin_watson_test(residuals)
        results['durbin_watson_test'] = durbin_watson

        return results

    def _diebold_mariano_test(self, predictions: np.ndarray, actuals: np.ndarray) -> float:
        """Diebold-Mariano test for predictive accuracy."""
        errors = predictions - actuals
        n = len(errors)

        # Calculate test statistic
        mean_error = np.mean(errors)
        dm_statistic = mean_error / np.sqrt(np.var(errors) / n)

        # Convert to p-value (simplified)
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_statistic)))

        return p_value

    def _ljung_box_test(self, residuals: np.ndarray, max_lag: int = 20) -> float:
        """Ljung-Box test for autocorrelation in residuals."""
        n = len(residuals)

        # Calculate test statistic
        q_stat = 0
        for lag in range(1, min(max_lag, n // 2)):
            autocorr = np.corrcoef(residuals[:-lag], residuals[lag:])[0, 1]
            q_stat += (autocorr ** 2) / (n - lag)

        q_stat *= n * (n + 2)

        # Convert to p-value
        p_value = 1 - stats.chi2.cdf(q_stat, max_lag)

        return p_value

    def _jarque_bera_test(self, residuals: np.ndarray) -> float:
        """Jarque-Bera test for normality."""
        n = len(residuals)
        skewness = stats.skew(residuals)
        kurtosis = stats.kurtosis(residuals)

        jb_stat = (n / 6) * (skewness ** 2 + (kurtosis ** 2) / 4)

        # Convert to p-value
        p_value = 1 - stats.chi2.cdf(jb_stat, 2)

        return p_value

    def _durbin_watson_test(self, residuals: np.ndarray) -> float:
        """Durbin-Watson test for autocorrelation."""
        n = len(residuals)

        # Calculate test statistic
        numerator = np.sum(np.diff(residuals) ** 2)
        denominator = np.sum(residuals ** 2)

        dw_stat = numerator / denominator if denominator > 0 else 0

        return dw_stat


class ComprehensiveEvaluator:
    """Comprehensive evaluation system combining all metrics."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config['logging'], __name__)

        # Initialize all analyzers
        self.metrics_calculator = AdvancedMetricsCalculator(config)
        self.backtest_analyzer = BacktestAnalyzer(config)
        self.uncertainty_analyzer = UncertaintyAnalyzer(config)
        self.statistical_tester = StatisticalTester(config)

    def evaluate_predictions(self, predictions: Dict[str, PredictionResult],
                           price_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Comprehensive evaluation of all prediction types."""
        results = {}

        for prediction_type, pred_result in predictions.items():
            if prediction_type == 'direction':
                results[prediction_type] = self.metrics_calculator.calculate_direction_metrics(pred_result)
            elif prediction_type in ['ohlc', 'volatility']:
                results[prediction_type] = self.metrics_calculator.calculate_regression_metrics(pred_result)

            # Uncertainty analysis if available
            uncertainty_results = self.uncertainty_analyzer.analyze_prediction_uncertainty(pred_result)
            results[f'{prediction_type}_uncertainty'] = uncertainty_results

        # Financial evaluation if price data available
        if price_data is not None:
            combined_predictions = self._combine_predictions(predictions)
            financial_results = self.metrics_calculator.calculate_financial_metrics(combined_predictions)
            results['financial'] = financial_results

        # Statistical tests
        if 'ohlc' in predictions:
            statistical_results = self.statistical_tester.run_statistical_tests(predictions['ohlc'])
            results['statistical'] = statistical_results

        return results

    def _combine_predictions(self, predictions: Dict[str, PredictionResult]) -> PredictionResult:
        """Combine different prediction types into a single result for financial evaluation."""
        # Simplified combination - in practice, you'd use more sophisticated methods
        return predictions.get('ohlc', list(predictions.values())[0])

    def generate_evaluation_report(self, evaluation_results: Dict[str, Any],
                                 save_path: Optional[str] = None) -> str:
        """Generate comprehensive evaluation report."""
        report_lines = [
            "# Comprehensive Model Evaluation Report",
            "=" * 50,
            ""
        ]

        # Direction metrics
        if 'direction' in evaluation_results:
            report_lines.extend([
                "## Direction Prediction Metrics",
                "-" * 30,
                f"Accuracy: {evaluation_results['direction']['accuracy']:.4f}",
                f"Precision: {evaluation_results['direction']['precision']:.4f}",
                f"Recall: {evaluation_results['direction']['recall']:.4f}",
                f"F1 Score: {evaluation_results['direction']['f1_score']:.4f}",
                ""
            ])

        # Regression metrics
        for metric_type in ['ohlc', 'volatility']:
            if metric_type in evaluation_results:
                report_lines.extend([
                    f"## {metric_type.upper()} Prediction Metrics",
                    "-" * 30,
                    f"RMSE: {evaluation_results[metric_type]['rmse']:.4f}",
                    f"MAE: {evaluation_results[metric_type]['mae']:.4f}",
                    f"R² Score: {evaluation_results[metric_type]['r2_score']:.4f}",
                    f"MAPE: {evaluation_results[metric_type]['mape']:.2f}%",
                    ""
                ])

        # Financial metrics
        if 'financial' in evaluation_results:
            report_lines.extend([
                "## Financial Performance",
                "-" * 30,
                f"Simulated Total Return: {evaluation_results['financial']['simulated_total_return']:.2%}",
                f"Simulated Sharpe Ratio: {evaluation_results['financial']['simulated_sharpe_ratio']:.4f}",
                f"Simulated Max Drawdown: {evaluation_results['financial']['simulated_max_drawdown']:.2%}",
                f"Simulated Win Rate: {evaluation_results['financial']['simulated_win_rate']:.2%}",
                ""
            ])

        # Uncertainty analysis
        for metric_type in ['ohlc', 'volatility']:
            uncertainty_key = f'{metric_type}_uncertainty'
            if uncertainty_key in evaluation_results:
                unc_results = evaluation_results[uncertainty_key]
                if unc_results.get('uncertainty_available', False):
                    report_lines.extend([
                        f"## {metric_type.upper()} Uncertainty Analysis",
                        "-" * 30,
                        f"Mean Uncertainty: {unc_results['mean_uncertainty']:.4f}",
                        f"Uncertainty Quality: {unc_results.get('uncertainty_quality', 0):.4f}",
                        ""
                    ])

        # Statistical tests
        if 'statistical' in evaluation_results:
            report_lines.extend([
                "## Statistical Tests",
                "-" * 30,
                f"Diebold-Mariano Test p-value: {evaluation_results['statistical']['diebold_mariano_test']:.4f}",
                f"Ljung-Box Test p-value: {evaluation_results['statistical']['ljung_box_test']:.4f}",
                f"Jarque-Bera Test p-value: {evaluation_results['statistical']['jarque_bera_test']:.4f}",
                ""
            ])

        # Summary and recommendations
        report_lines.extend([
            "## Summary and Recommendations",
            "-" * 30,
            "This report provides a comprehensive evaluation of the model's performance across multiple dimensions.",
            "Key areas to focus on:",
            "- Prediction accuracy and calibration",
            "- Financial performance and risk metrics",
            "- Uncertainty quantification quality",
            "- Statistical properties of residuals",
            "",
            "Generated by Advanced Evaluation System"
        ])

        report = "\n".join(report_lines)

        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            self.logger.info(f"Evaluation report saved to {save_path}")

        return report
