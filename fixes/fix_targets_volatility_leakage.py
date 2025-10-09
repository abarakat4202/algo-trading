"""
Fix for volatility calculation data leakage in targets.py

ISSUE: Volatility targets include future information
SOLUTION: Calculate forward-looking volatility correctly
"""

def create_forward_volatility_targets(df, horizon):
    """
    Calculate TRUE forward-looking volatility for each time point.
    
    For time t, we need volatility over [t+1, t+horizon], NOT [t-horizon+1, t]
    """
    import pandas as pd
    import numpy as np
    
    # Calculate returns
    returns = df['close'].pct_change()
    
    # For each point, calculate FUTURE volatility
    # We need to shift the volatility calculation forward
    forward_vol = pd.Series(index=df.index, dtype=np.float32)
    
    for i in range(len(df) - horizon):
        # Calculate volatility of FUTURE returns
        future_returns = returns.iloc[i+1:i+horizon+1]
        forward_vol.iloc[i] = future_returns.std()
    
    # Fill last values with the last calculated volatility
    forward_vol = forward_vol.fillna(method='ffill')
    
    return forward_vol.values


def fixed_calculate_enhanced_volatility(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    FIXED: Calculate forward-looking volatility using multiple estimators.
    
    This calculates the volatility we expect to see OVER THE NEXT horizon periods,
    not the historical volatility up to this point.
    """
    vol_estimators = {}
    
    # Close-based forward volatility
    if 'close' in df.columns:
        returns = df['close'].pct_change()
        # Shift to get FUTURE volatility
        forward_vol = returns.rolling(horizon).std().shift(-horizon)
        vol_estimators['close'] = forward_vol
    
    # Advanced volatility estimators (if available)
    # These need to be forward-shifted as well
    for vol_type in ['parkinson_vol', 'gk_vol', 'rs_vol']:
        if vol_type in df.columns:
            # These are already volatility estimates, just need forward shift
            forward_vol = df[vol_type].rolling(horizon).mean().shift(-horizon)
            vol_estimators[vol_type] = forward_vol
    
    if not vol_estimators:
        # Fallback
        returns = df['close'].pct_change()
        forward_vol = returns.rolling(horizon).std().shift(-horizon)
        vol_estimators['close'] = forward_vol
    
    # Weighted combination
    weights = self.config['data'].get('volatility_weights', {
        'close': 0.4,
        'parkinson_vol': 0.3,
        'gk_vol': 0.2,
        'rs_vol': 0.1
    })
    
    combined_vol = pd.Series(0, index=df.index)
    total_weight = 0
    
    for vol_type, vol_series in vol_estimators.items():
        weight = weights.get(vol_type, 0.1)
        combined_vol += weight * vol_series.fillna(0)
        total_weight += weight
    
    # Normalize weights
    if total_weight > 0:
        combined_vol /= total_weight
    
    # Handle NaN values - forward fill then backward fill
    # This is OK because we're at the end of the data
    combined_vol = combined_vol.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    return combined_vol.values.astype(np.float32)