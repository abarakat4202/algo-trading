"""
Trading signal generation and risk management.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass
from enum import Enum
from utils.logging import setup_logging


class SignalType(Enum):
    """Trading signal types."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradingSignal:
    """Trading signal with metadata."""
    signal_type: SignalType
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    timestamp: pd.Timestamp
    predicted_ohlc: np.ndarray
    predicted_volatility: np.ndarray
    risk_reward_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert signal to dictionary."""
        return {
            'signal_type': self.signal_type.value,
            'confidence': self.confidence,
            'entry_price': self.entry_price,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'position_size': self.position_size,
            'timestamp': self.timestamp.isoformat(),
            'predicted_ohlc': self.predicted_ohlc.tolist(),
            'predicted_volatility': self.predicted_volatility.tolist(),
            'risk_reward_ratio': self.risk_reward_ratio
        }


class BasicRiskManager:
    """Basic risk management utilities."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config['risk_management'].get('basic')
        self.logger = setup_logging(config['logging'], __name__)

    def calculate_position_size(self, entry_price: float, stop_loss: float,
                              account_balance: float, risk_percentage: float) -> float:
        """Calculate position size based on risk management rules."""
        risk_amount = account_balance * risk_percentage
        risk_per_share = abs(entry_price - stop_loss)

        if risk_per_share == 0:
            return 0.0

        position_size = risk_amount / risk_per_share
        return position_size

    def validate_signal(self, signal: TradingSignal, current_price: float,
                       current_atr: float) -> bool:
        """Validate trading signal based on risk criteria."""
        # Check minimum confidence
        if signal.confidence < self.config['min_confidence'] / 100:
            return False

        if signal.risk_reward_ratio < 1.5:
            return False

        # Check position size limits - use config value
        max_single_position_pct = self.config.get('max_single_position_pct', 0.1)
        max_position = self.config['default_account_balance'] * max_single_position_pct
        if signal.position_size > max_position:
            return False

        # Check stop loss distance (should be reasonable relative to ATR)
        stop_distance = abs(signal.entry_price - signal.stop_loss) / current_price
        max_stop_distance = current_atr * 5  # Max 5x ATR

        if stop_distance > max_stop_distance:
            return False

        return True

    def adjust_stop_loss(self, signal: TradingSignal, current_price: float,
                        trailing_atr: float) -> TradingSignal:
        """Adjust stop loss using trailing stop logic."""
        if signal.signal_type == SignalType.BUY:
            # Trail stop loss upward
            new_stop = signal.entry_price + (trailing_atr * self.config['atr_multiplier_sl'])
            if new_stop > signal.stop_loss:
                signal.stop_loss = new_stop
        elif signal.signal_type == SignalType.SELL:
            # Trail stop loss downward
            new_stop = signal.entry_price - (trailing_atr * self.config['atr_multiplier_sl'])
            if new_stop < signal.stop_loss:
                signal.stop_loss = new_stop

        return signal


class SignalGenerator:
    """Generate trading signals from predictions (configurable risk strategy)."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config['risk_management']
        # Choose risk strategy: 'basic' (default) or 'advanced'
        strategy = (self.config.get('risk_strategy') or self.config.get('strategy') or 'basic').lower()
        self.strategy = 'advanced' if strategy in ('advanced', 'enhanced') else 'basic'
        if self.strategy == 'advanced':
            try:
                from .risk import AdvancedRiskManager
                self.advanced_risk = AdvancedRiskManager(config)
                self.basic_risk = None
            except Exception:
                # Fallback to basic if advanced cannot initialize
                self.advanced_risk = None
                self.basic_risk = BasicRiskManager(config)
                self.strategy = 'basic'
        else:
            self.advanced_risk = None
            self.basic_risk = BasicRiskManager(config)

        self.logger = setup_logging(config['logging'], __name__)

    def generate_signal(self, predictions: Dict[str, Any], current_price: float,
                       current_atr: float, timestamp: pd.Timestamp) -> Optional[TradingSignal]:
        """Generate trading signal from model predictions."""
        direction = predictions['direction']
        direction_confidence = predictions['direction_confidence']
        ohlc_preds = predictions['ohlc']
        volatility_preds = predictions['volatility']

        # Determine signal type
        if direction == 2 and direction_confidence > self.config['min_confidence'] / 100:
            signal_type = SignalType.BUY
        elif direction == 0 and direction_confidence > self.config['min_confidence'] / 100:
            signal_type = SignalType.SELL
        else:
            signal_type = SignalType.HOLD

        if signal_type == SignalType.HOLD:
            return None

        # Calculate levels
        entry_price = current_price

        # Stop loss based on ATR
        atr_multiplier_sl = self.config['atr_multiplier_sl']
        stop_loss = (entry_price - (current_atr * atr_multiplier_sl) if signal_type == SignalType.BUY
                    else entry_price + (current_atr * atr_multiplier_sl))

        # Take profit based on ATR
        atr_multiplier_tp = self.config['atr_multiplier_tp']
        take_profit = (entry_price + (current_atr * atr_multiplier_tp) if signal_type == SignalType.BUY
                      else entry_price - (current_atr * atr_multiplier_tp))

        # Calculate position size and levels using chosen risk strategy
        if self.strategy == 'advanced' and self.advanced_risk is not None:
            risk_levels = self.advanced_risk.calculate_dynamic_levels(
                entry_price,
                signal_type.value,
                {
                    'confidence': float(direction_confidence),
                },
                current_atr,
                predictions.get('volatility', []) if isinstance(predictions.get('volatility'), np.ndarray) else []
            )
            # Override stop_loss and take_profit with advanced levels if available
            stop_loss = risk_levels.get('stop_loss', stop_loss) or stop_loss
            take_profit = risk_levels.get('take_profit', take_profit) or take_profit
            position_size = self.advanced_risk.calculate_position_size(
                entry_price,
                stop_loss,
                float(direction_confidence),
                float(np.mean(predictions.get('volatility'))) if isinstance(predictions.get('volatility'), np.ndarray) else 0.0,
                float(self.config['default_account_balance'])
            )
        else:
            position_size = self.basic_risk.calculate_position_size(
                entry_price, stop_loss, self.config['default_account_balance'],
                self.config['risk_percentage']
            )

        # Calculate risk-reward ratio
        risk = abs(entry_price - stop_loss)
        reward = abs(entry_price - take_profit)
        risk_reward_ratio = reward / risk if risk > 0 else 0.0

        signal = TradingSignal(
            signal_type=signal_type,
            confidence=direction_confidence,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            timestamp=timestamp,
            predicted_ohlc=ohlc_preds,
            predicted_volatility=volatility_preds,
            risk_reward_ratio=risk_reward_ratio
        )

        # Validate signal
        if self.strategy == 'advanced' and self.advanced_risk is not None:
            # Basic validation using the same rules for consistency
            if risk_reward_ratio < 1.5:
                return None
        else:
            if not self.basic_risk.validate_signal(signal, current_price, current_atr):
                return None

        return signal

    def generate_signals_batch(self, predictions_list: List[Dict[str, Any]],
                             prices: List[float], atrs: List[float],
                             timestamps: List[pd.Timestamp]) -> List[TradingSignal]:
        """Generate multiple trading signals."""
        signals = []

        for predictions, price, atr, timestamp in zip(predictions_list, prices, atrs, timestamps):
            signal = self.generate_signal(predictions, price, atr, timestamp)
            if signal:
                signals.append(signal)

        return signals


class PortfolioManager:
    """Manage trading portfolio and positions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logging(config.get('logging', {}), __name__)
        self.positions = []
        self.account_balance = config['default_account_balance']

    def add_position(self, signal: TradingSignal) -> bool:
        """Add new position to portfolio."""
        # Check if we have enough balance
        required_balance = signal.entry_price * signal.position_size
        if required_balance > self.account_balance:
            self.logger.warning("Insufficient balance for position")
            return False

        self.positions.append(signal)
        self.account_balance -= required_balance
        self.logger.info(f"Added {signal.signal_type.value} position: {signal.position_size} shares at {signal.entry_price}")
        return True

    def update_positions(self, current_price: float) -> List[TradingSignal]:
        """Update existing positions and check for exits."""
        closed_positions = []

        for position in self.positions[:]:  # Copy list to avoid modification during iteration
            if self._should_close_position(position, current_price):
                closed_positions.append(position)
                self._close_position(position, current_price)

        return closed_positions

    def _should_close_position(self, position: TradingSignal, current_price: float) -> bool:
        """Check if position should be closed."""
        if position.signal_type == SignalType.BUY:
            # Close if price hits stop loss or take profit
            return (current_price <= position.stop_loss or
                   current_price >= position.take_profit)
        else:  # SELL position
            return (current_price >= position.stop_loss or
                   current_price <= position.take_profit)

    def _close_position(self, position: TradingSignal, current_price: float) -> None:
        """Close position and update account balance."""
        # Calculate P&L
        if position.signal_type == SignalType.BUY:
            pnl = (current_price - position.entry_price) * position.position_size
        else:
            pnl = (position.entry_price - current_price) * position.position_size

        self.account_balance += (position.entry_price * position.position_size) + pnl
        self.positions.remove(position)

        self.logger.info(f"Closed {position.signal_type.value} position. P&L: {pnl:.2f}, New balance: {self.account_balance:.2f}")

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get portfolio summary."""
        total_exposure = sum(pos.entry_price * pos.position_size for pos in self.positions)
        unrealized_pnl = 0.0

        for position in self.positions:
            # This is a simplified calculation - in reality would use current market price
            if position.signal_type == SignalType.BUY:
                unrealized_pnl += (position.entry_price - position.entry_price) * position.position_size  # Placeholder
            else:
                unrealized_pnl += (position.entry_price - position.entry_price) * position.position_size  # Placeholder

        return {
            'account_balance': self.account_balance,
            'total_exposure': total_exposure,
            'unrealized_pnl': unrealized_pnl,
            'num_positions': len(self.positions),
            'positions': [pos.to_dict() for pos in self.positions]
        }
