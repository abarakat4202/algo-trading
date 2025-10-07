#!/usr/bin/env python3
"""
Centralized Metrics Calculator - Quick Win #1
Eliminates duplicate metric calculations across the codebase
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging


class MetricsCalculator:
    """
    Centralized metrics calculation utility.
    Eliminates duplicate code in evaluation.py, risk.py, and other modules.
    """
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02, 
                              periods_per_year: int = 252) -> float:
        """
        Calculate Sharpe ratio (SINGLE SOURCE OF TRUTH).
        
        Args:
            returns: Array of returns
            risk_free_rate: Annual risk-free rate (default 2%)
            periods_per_year: Number of periods per year (252 for daily, 252*24*4 for 15min)
            
        Returns:
            Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0
            
        returns_array = np.array(returns)
        excess_returns = returns_array - risk_free_rate / periods_per_year
        
        if np.std(excess_returns) == 0:
            return 0.0
            
        return np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(excess_returns)
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.02,
                               periods_per_year: int = 252) -> float:
        """
        Calculate Sortino ratio (downside deviation only).
        
        Args:
            returns: Array of returns
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year
            
        Returns:
            Sortino ratio
        """
        if len(returns) < 2:
            return 0.0
            
        returns_array = np.array(returns)
        excess_returns = returns_array - risk_free_rate / periods_per_year
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return float('inf')
            
        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return float('inf')
            
        return np.sqrt(periods_per_year) * np.mean(excess_returns) / downside_std
    
    @staticmethod
    def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
        """
        Calculate maximum drawdown (SINGLE SOURCE OF TRUTH).
        
        Args:
            portfolio_values: Array of portfolio values over time
            
        Returns:
            Maximum drawdown as a fraction (0.15 = 15% drawdown)
        """
        if len(portfolio_values) < 2:
            return 0.0
            
        portfolio_values = np.array(portfolio_values)
        peak = portfolio_values[0]
        max_dd = 0.0
        
        for value in portfolio_values[1:]:
            if value > peak:
                peak = value
            dd = (peak - value) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
            
        return max_dd
    
    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray, portfolio_values: np.ndarray,
                              periods_per_year: int = 252) -> float:
        """
        Calculate Calmar ratio (return / max drawdown).
        
        Args:
            returns: Array of returns
            portfolio_values: Array of portfolio values
            periods_per_year: Number of periods per year
            
        Returns:
            Calmar ratio
        """
        if len(returns) < 2 or len(portfolio_values) < 2:
            return 0.0
            
        annual_return = np.mean(returns) * periods_per_year
        max_dd = MetricsCalculator.calculate_max_drawdown(portfolio_values)
        
        if max_dd == 0:
            return float('inf')
            
        return annual_return / max_dd
    
    @staticmethod
    def calculate_var(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR).
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level (0.95 = 95%)
            
        Returns:
            VaR value (positive number representing potential loss)
        """
        if len(returns) < 2:
            return 0.0
            
        return -np.percentile(returns, (1 - confidence_level) * 100)
    
    @staticmethod
    def calculate_cvar(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR) / Expected Shortfall.
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level (0.95 = 95%)
            
        Returns:
            CVaR value (average loss beyond VaR)
        """
        if len(returns) < 2:
            return 0.0
            
        var = -np.percentile(returns, (1 - confidence_level) * 100)
        return -np.mean(returns[returns <= -var])
    
    @staticmethod
    def calculate_win_rate(trades: List[Dict]) -> float:
        """
        Calculate win rate from trade list.
        
        Args:
            trades: List of trade dictionaries with 'pnl' key
            
        Returns:
            Win rate as fraction (0.65 = 65%)
        """
        if not trades:
            return 0.0
            
        winning_trades = sum(1 for trade in trades if trade.get('pnl', 0) > 0)
        return winning_trades / len(trades)
    
    @staticmethod
    def calculate_profit_factor(trades: List[Dict]) -> float:
        """
        Calculate profit factor (gross profit / gross loss).
        
        Args:
            trades: List of trade dictionaries with 'pnl' key
            
        Returns:
            Profit factor (>1 is profitable)
        """
        if not trades:
            return 0.0
            
        gross_profit = sum(trade.get('pnl', 0) for trade in trades if trade.get('pnl', 0) > 0)
        gross_loss = abs(sum(trade.get('pnl', 0) for trade in trades if trade.get('pnl', 0) < 0))
        
        if gross_loss == 0:
            return float('inf') if gross_profit > 0 else 0.0
            
        return gross_profit / gross_loss
    
    @staticmethod
    def calculate_avg_win_loss_ratio(trades: List[Dict]) -> float:
        """
        Calculate average win to average loss ratio.
        
        Args:
            trades: List of trade dictionaries with 'pnl' key
            
        Returns:
            Win/Loss ratio
        """
        if not trades:
            return 0.0
            
        wins = [trade.get('pnl', 0) for trade in trades if trade.get('pnl', 0) > 0]
        losses = [abs(trade.get('pnl', 0)) for trade in trades if trade.get('pnl', 0) < 0]
        
        if not wins or not losses:
            return 0.0
            
        return np.mean(wins) / np.mean(losses)
    
    @staticmethod
    def calculate_comprehensive_metrics(returns: np.ndarray, 
                                       portfolio_values: np.ndarray,
                                       trades: Optional[List[Dict]] = None,
                                       risk_free_rate: float = 0.02,
                                       periods_per_year: int = 252) -> Dict[str, float]:
        """
        Calculate all metrics at once (RECOMMENDED).
        
        Args:
            returns: Array of returns
            portfolio_values: Array of portfolio values
            trades: Optional list of trades
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'sharpe_ratio': MetricsCalculator.calculate_sharpe_ratio(
                returns, risk_free_rate, periods_per_year
            ),
            'sortino_ratio': MetricsCalculator.calculate_sortino_ratio(
                returns, risk_free_rate, periods_per_year
            ),
            'max_drawdown': MetricsCalculator.calculate_max_drawdown(portfolio_values),
            'calmar_ratio': MetricsCalculator.calculate_calmar_ratio(
                returns, portfolio_values, periods_per_year
            ),
            'var_95': MetricsCalculator.calculate_var(returns, 0.95),
            'var_99': MetricsCalculator.calculate_var(returns, 0.99),
            'cvar_95': MetricsCalculator.calculate_cvar(returns, 0.95),
            'total_return': (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] if len(portfolio_values) > 0 else 0.0,
            'volatility': np.std(returns) * np.sqrt(periods_per_year) if len(returns) > 0 else 0.0,
        }
        
        # Add trade-based metrics if provided
        if trades:
            metrics.update({
                'win_rate': MetricsCalculator.calculate_win_rate(trades),
                'profit_factor': MetricsCalculator.calculate_profit_factor(trades),
                'avg_win_loss_ratio': MetricsCalculator.calculate_avg_win_loss_ratio(trades),
                'total_trades': len(trades),
            })
        
        return metrics


class PerformanceTracker:
    """Track performance metrics over time."""
    
    def __init__(self):
        self.returns_history = []
        self.portfolio_values = []
        self.trades = []
        
    def add_return(self, return_value: float):
        """Add a return to history."""
        self.returns_history.append(return_value)
        
    def add_portfolio_value(self, value: float):
        """Add portfolio value."""
        self.portfolio_values.append(value)
        
    def add_trade(self, trade: Dict):
        """Add a trade."""
        self.trades.append(trade)
        
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current performance metrics."""
        if not self.returns_history or not self.portfolio_values:
            return {}
            
        return MetricsCalculator.calculate_comprehensive_metrics(
            np.array(self.returns_history),
            np.array(self.portfolio_values),
            self.trades
        )
    
    def reset(self):
        """Reset all tracking."""
        self.returns_history = []
        self.portfolio_values = []
        self.trades = []
