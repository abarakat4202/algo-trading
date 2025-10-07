#!/usr/bin/env python3
"""
Enhanced risk management utilities with advanced features from legacy codebase.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass
from enum import Enum
from utils.logging import setup_logging


# =============================================================================
# Advanced Risk Management Components (from legacy)
# =============================================================================

class MarketRegime(Enum):
    """Market regime classifications."""
    LOW_VOLATILITY = "low_volatility"
    HIGH_VOLATILITY = "high_volatility"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    BREAKOUT = "breakout"
    UNKNOWN = "unknown"


@dataclass
class RiskLevel:
    """Risk level configuration."""
    max_position_size: float
    max_total_exposure: float
    stop_loss_multiplier: float
    take_profit_multiplier: float
    position_size_multiplier: float


@dataclass
class PredictionResult:
    """Structured prediction result with uncertainty."""
    direction: str
    confidence: float
    ohlc_predictions: np.ndarray
    volatility_forecast: np.ndarray
    uncertainty_quantiles: Optional[np.ndarray] = None
    prediction_variance: Optional[np.ndarray] = None


class MarketRegimeDetector:
    """Advanced market regime detection system."""

    def __init__(self, lookback_period: int = 20):
        self.lookback_period = lookback_period
        self.regime_history = []

    def detect_regime(self, price_data: pd.DataFrame, volatility_data: pd.Series) -> MarketRegime:
        """Detect current market regime."""
        if len(price_data) < self.lookback_period:
            return MarketRegime.UNKNOWN

        recent_prices = price_data['close'].tail(self.lookback_period)
        recent_volatility = volatility_data.tail(self.lookback_period)

        # Calculate trend strength
        trend_strength = self._calculate_trend_strength(recent_prices)

        # Calculate volatility regime
        avg_volatility = recent_volatility.mean()
        current_volatility = recent_volatility.iloc[-1]
        volatility_ratio = current_volatility / avg_volatility

        # Classify regime
        if volatility_ratio > 1.5:
            if trend_strength > 0.6:
                return MarketRegime.BREAKOUT
            else:
                return MarketRegime.HIGH_VOLATILITY
        elif volatility_ratio < 0.7:
            return MarketRegime.LOW_VOLATILITY
        else:
            if abs(trend_strength) > 0.5:
                if trend_strength > 0:
                    return MarketRegime.TRENDING_UP
                else:
                    return MarketRegime.TRENDING_DOWN
            else:
                return MarketRegime.RANGING

    def _calculate_trend_strength(self, prices: pd.Series) -> float:
        """Calculate trend strength using linear regression."""
        x = np.arange(len(prices))
        y = prices.values

        # Linear regression slope
        slope = np.polyfit(x, y, 1)[0]

        # Normalize by price level
        avg_price = prices.mean()
        normalized_slope = slope / avg_price

        return np.tanh(normalized_slope * 100)  # Scale and bound between -1 and 1

    def get_regime_multiplier(self, regime: MarketRegime) -> float:
        """Get position size multiplier for different regimes."""
        multipliers = {
            MarketRegime.LOW_VOLATILITY: 1.2,
            MarketRegime.HIGH_VOLATILITY: 0.6,
            MarketRegime.TRENDING_UP: 1.3,
            MarketRegime.TRENDING_DOWN: 0.8,
            MarketRegime.RANGING: 0.9,
            MarketRegime.BREAKOUT: 1.1,
            MarketRegime.UNKNOWN: 0.7
        }
        return multipliers.get(regime, 0.7)


class AdvancedRiskManager:
    """Advanced risk management with dynamic adjustments."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)

        # Risk parameters
        self.base_risk_pct = config.get('base_risk_percentage', 0.02)
        self.max_risk_pct = config.get('max_risk_percentage', 0.05)
        self.atr_sl_multiplier = config.get('atr_stop_loss_multiplier', 2.0)
        self.atr_tp_multiplier = config.get('atr_take_profit_multiplier', 4.0)
        self.min_risk_reward_ratio = config.get('min_risk_reward_ratio', 2.0)

        # Advanced features
        self.volatility_adjustment = config.get('volatility_adjustment', True)
        self.confidence_scaling = config.get('confidence_scaling', True)
        self.regime_awareness = config.get('regime_awareness', True)
        self.correlation_adjustment = config.get('correlation_adjustment', True)

        # Market regime detector
        self.regime_detector = MarketRegimeDetector()
        self.current_regime = MarketRegime.UNKNOWN

        # Risk tracking
        self.account_balance = config.get('default_account_balance', 10000)
        self.current_exposure = 0.0
        self.daily_pnl = []
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        self.peak_value = self.account_balance

    def calculate_dynamic_levels(self, current_price: float, direction: str,
                                prediction_result: Dict[str, Any], atr_value: float,
                                volatility_forecast: List[float]) -> Dict[str, Optional[float]]:
        """Calculate adaptive stop loss and take profit levels."""
        # Base ATR-based levels
        atr_sl = self.atr_sl_multiplier * atr_value
        atr_tp = self.atr_tp_multiplier * atr_value

        # Volatility adjustment
        if self.volatility_adjustment and volatility_forecast:
            avg_vol = np.mean(volatility_forecast)
            current_vol_estimate = atr_value / current_price  # Approximate current volatility
            vol_adjustment = min(2.0, max(0.5, avg_vol / max(current_vol_estimate, 1e-6)))
            atr_sl *= vol_adjustment
            atr_tp *= vol_adjustment

        # Confidence scaling
        confidence = prediction_result.get('confidence', 0.5)
        if self.confidence_scaling:
            confidence_factor = 0.5 + confidence
            atr_sl *= (2 - confidence_factor)  # Reduce SL for high confidence
            atr_tp *= confidence_factor       # Increase TP for high confidence

        # Calculate levels
        if direction.upper() == 'BUY':
            stop_loss = current_price - atr_sl
            take_profit = current_price + atr_tp
        else:
            stop_loss = current_price + atr_sl
            take_profit = current_price - atr_tp

        # Ensure minimum risk-reward ratio
        risk = abs(current_price - stop_loss)
        reward = abs(take_profit - current_price)
        risk_reward_ratio = reward / risk if risk > 0 else 0

        if risk_reward_ratio < self.min_risk_reward_ratio:
            # Adjust take profit to meet minimum ratio
            if direction.upper() == 'BUY':
                take_profit = current_price + (risk * self.min_risk_reward_ratio)
            else:
                take_profit = current_price - (risk * self.min_risk_reward_ratio)
            risk_reward_ratio = self.min_risk_reward_ratio

        return {
            'entry': round(current_price, 2),
            'stop_loss': round(stop_loss, 2),
            'take_profit': round(take_profit, 2),
            'risk_reward_ratio': round(risk_reward_ratio, 2) if risk_reward_ratio else None
        }

    def calculate_position_size(self, current_price: float, stop_loss: Optional[float],
                               direction_confidence: float, market_volatility: float,
                               account_balance: float) -> float:
        """Calculate dynamic position size with advanced adjustments."""
        # Base risk amount
        base_risk = account_balance * self.base_risk_pct

        # Confidence scaling
        if self.confidence_scaling:
            confidence_multiplier = 0.5 + direction_confidence
            adjusted_risk = base_risk * confidence_multiplier
        else:
            adjusted_risk = base_risk

        # Volatility adjustment
        if self.volatility_adjustment:
            vol_adjustment = max(0.3, min(2.0, 1.0 / (1.0 + market_volatility * 2)))
            adjusted_risk *= vol_adjustment

        # Market regime adjustment
        if self.regime_awareness:
            regime_multiplier = self.regime_detector.get_regime_multiplier(self.current_regime)
            adjusted_risk *= regime_multiplier

        # Calculate position size
        if stop_loss is not None and current_price != stop_loss:
            price_diff = abs(current_price - stop_loss)
            position_size = adjusted_risk / price_diff if price_diff > 0 else 0.0
        else:
            # Fallback: use percentage of account
            position_size = adjusted_risk / (current_price * 0.02)  # Assume 2% risk per trade

        # Apply maximum risk limit
        max_position_risk = account_balance * self.max_risk_pct
        if position_size * abs(current_price - (stop_loss or current_price)) > max_position_risk:
            position_size = max_position_risk / abs(current_price - (stop_loss or current_price))

        return round(position_size, 4)

    def update_market_regime(self, price_data: pd.DataFrame, volatility_data: pd.Series) -> None:
        """Update current market regime."""
        self.current_regime = self.regime_detector.detect_regime(price_data, volatility_data)
        self.regime_detector.regime_history.append(self.current_regime)

        # Keep only recent history
        if len(self.regime_detector.regime_history) > 100:
            self.regime_detector.regime_history = self.regime_detector.regime_history[-100:]

    def check_portfolio_exposure(self, proposed_position_size: float, current_price: float) -> bool:
        """Check if proposed position exceeds portfolio exposure limits."""
        proposed_exposure = proposed_position_size * current_price
        max_total_exposure = self.account_balance * 0.25  # Max 25% of account in single asset

        return (self.current_exposure + proposed_exposure) <= max_total_exposure

    def update_drawdown_tracking(self, current_value: float) -> None:
        """Update drawdown tracking with advanced logic."""
        if current_value > self.peak_value:
            self.peak_value = current_value
            self.current_drawdown = 0.0
        else:
            self.current_drawdown = (self.peak_value - current_value) / self.peak_value

        self.max_drawdown = max(self.max_drawdown, self.current_drawdown)

        # Dynamic risk reduction during drawdown
        if self.current_drawdown > 0.05:  # 5% drawdown
            drawdown_factor = 1.0 - (self.current_drawdown * 0.5)
            self.base_risk_pct = min(self.base_risk_pct, self.config.get('base_risk_percentage', 0.02) * drawdown_factor)

    def get_advanced_risk_metrics(self) -> Dict[str, float]:
        """Get comprehensive risk metrics."""
        sharpe_ratio = self._calculate_sharpe_ratio()
        sortino_ratio = self._calculate_sortino_ratio()
        var_95 = self._calculate_var(0.95)
        var_99 = self._calculate_var(0.99)
        expected_shortfall = self._calculate_expected_shortfall(0.95)

        return {
            'max_drawdown': self.max_drawdown,
            'current_drawdown': self.current_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall': expected_shortfall,
            'current_regime': self.current_regime.value,
            'account_balance': self.account_balance,
            'current_exposure': self.current_exposure
        }

    def _calculate_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio with risk-free rate adjustment."""
        if len(self.daily_pnl) < 30:
            return 0.0

        returns = np.array(self.daily_pnl)
        excess_returns = returns - 0.02 / 252  # Assuming 2% annual risk-free rate
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0.0

    def _calculate_sortino_ratio(self) -> float:
        """Calculate Sortino ratio focusing on downside volatility."""
        if len(self.daily_pnl) < 30:
            return 0.0

        returns = np.array(self.daily_pnl)
        downside_returns = returns[returns < 0]
        return np.sqrt(252) * np.mean(returns) / np.std(downside_returns) if len(downside_returns) > 0 else float('inf')

    def _calculate_var(self, confidence_level: float) -> float:
        """Calculate Value at Risk."""
        if len(self.daily_pnl) < 30:
            return 0.0

        returns = np.array(self.daily_pnl)
        return -np.percentile(returns, (1 - confidence_level) * 100)

    def _calculate_expected_shortfall(self, confidence_level: float) -> float:
        """Calculate Expected Shortfall (Conditional VaR)."""
        if len(self.daily_pnl) < 30:
            return 0.0

        returns = np.array(self.daily_pnl)
        var = -np.percentile(returns, (1 - confidence_level) * 100)
        return -np.mean(returns[returns <= -var])


class PortfolioRiskManager:
    """Advanced portfolio-level risk management."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)
        self.positions = {}
        self.correlation_matrix = None
        self.sector_exposure = {}

    def calculate_portfolio_var(self, positions: Dict[str, Dict], confidence_level: float = 0.95) -> float:
        """Calculate portfolio VaR considering correlations."""
        if not positions:
            return 0.0

        # Simplified portfolio VaR calculation
        # In practice, you'd use more sophisticated methods like Monte Carlo simulation
        position_values = []
        for symbol, pos_info in positions.items():
            position_value = pos_info['size'] * pos_info['price']
            position_values.append(position_value)

        if len(position_values) == 1:
            return abs(position_values[0]) * 0.02  # Simple estimate

        # Use basic diversification assumption
        total_exposure = sum(abs(val) for val in position_values)
        diversification_factor = min(0.8, 1.0 / np.sqrt(len(position_values)))

        return total_exposure * diversification_factor * 0.02

    def check_concentration_risk(self, proposed_position: Dict, existing_positions: Dict) -> bool:
        """Check if proposed position creates concentration risk."""
        # Check single position limit
        max_single_position = self.config.get('max_single_position_pct', 0.25)
        account_balance = self.config.get('default_account_balance', 10000)

        position_value = proposed_position['size'] * proposed_position['price']
        if position_value > account_balance * max_single_position:
            return False

        # Check total exposure limit
        max_total_exposure = self.config.get('max_total_exposure_pct', 1.0)
        current_exposure = sum(pos['size'] * pos['price'] for pos in existing_positions.values())
        total_exposure = current_exposure + position_value

        if total_exposure > account_balance * max_total_exposure:
            return False

        return True

    def optimize_portfolio_allocation(self, signals: List[Dict], account_balance: float) -> Dict[str, float]:
        """Optimize portfolio allocation across multiple signals."""
        if not signals:
            return {}

        # Simple equal weight allocation
        # In practice, you'd use mean-variance optimization or other methods
        num_signals = len(signals)
        base_allocation = account_balance / num_signals

        allocations = {}
        for signal in signals:
            symbol = signal.get('symbol', 'UNKNOWN')
            confidence = signal.get('confidence', 0.5)

            # Adjust allocation based on confidence
            adjusted_allocation = base_allocation * (0.5 + confidence)
            allocations[symbol] = adjusted_allocation

        return allocations

    def calculate_correlation_adjustment(self, symbol: str, correlation_matrix: np.ndarray) -> float:
        """Calculate correlation-based position size adjustment."""
        if correlation_matrix is None or symbol not in self.positions:
            return 1.0

        # Find symbol index (simplified)
        symbol_idx = list(self.positions.keys()).index(symbol)
        avg_correlation = np.mean(correlation_matrix[symbol_idx])

        # Reduce size for highly correlated assets
        if avg_correlation > 0.7:
            return 1.0 - (avg_correlation - 0.7) * 0.5
        else:
            return 1.0


class StressTester:
    """Stress testing for risk scenarios."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)

    def run_stress_test(self, portfolio_value: float, positions: Dict) -> Dict[str, float]:
        """Run stress test scenarios."""
        scenarios = {
            'market_crash': -0.30,
            'high_volatility': -0.15,
            'sector_crisis': -0.20,
            'black_swan': -0.50
        }

        results = {}
        for scenario_name, loss_pct in scenarios.items():
            stressed_value = portfolio_value * (1 + loss_pct)
            results[scenario_name] = stressed_value

        return results

    def check_stress_resistance(self, current_balance: float, positions: Dict) -> bool:
        """Check if portfolio can withstand stress scenarios."""
        stress_results = self.run_stress_test(current_balance, positions)
        min_stress_value = min(stress_results.values())

        # Check if portfolio remains above minimum threshold
        min_threshold = self.config.get('min_stress_threshold', current_balance * 0.5)
        print(f"Min stress value: {min_stress_value}, Min threshold: {min_threshold}")
        
        return min_stress_value >= min_threshold


# =============================================================================
# Enhanced Legacy Risk Management (from legacy)
# =============================================================================

