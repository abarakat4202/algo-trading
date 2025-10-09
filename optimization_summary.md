# Forex Direction Accuracy Optimization Summary

## Key Optimizations Applied

### 1. **Direction Classification Strategy**
- **Scheme**: `multi_class` (4 classes) for nuanced market movements
- **Thresholds**: Calibrated for 15-minute forex data
  - Strong moves: ±0.15% (0.0015)
  - Weak moves: ±0.05% (0.0005)
- **Rationale**: Captures both minor fluctuations and significant breakouts typical in forex

### 2. **Anti-Collapse Mechanisms** (CRITICAL)
Multiple layers of protection against single-class prediction collapse:

#### a) **Loss Function Selection**
- **Primary**: AsymmetricLoss with gamma_neg=4.0
  - Best for handling 4-class imbalance
  - Focuses on hard negative examples
  - Prevents over-prediction of majority class

#### b) **Entropy Regularization**
- Weight: 0.1 (aggressive)
- Forces model to maintain prediction diversity
- Penalizes low-entropy (concentrated) predictions

#### c) **Distribution Matching**
- Target: Uniform distribution
- Weight: 0.5
- Ensures batch-averaged predictions stay balanced

#### d) **Temperature Scaling**
- Start: 2.0 (very soft predictions)
- End: 1.2 (still soft after training)
- Prevents early confidence saturation

#### e) **Balanced Sampling**
- `force_batch_balance`: true
- StratifiedBatchSampler ensures every batch has equal class representation
- Critical for time series to maintain temporal order while balancing

### 3. **Multi-Stage Training Focus**
Progressive training stages with direction emphasis:
1. **Stage 1** (20 epochs): Direction only - establish pattern recognition
2. **Stage 2** (30 epochs): Direction + OHLC - maintain direction focus
3. **Stage 3** (40 epochs): All tasks - comprehensive learning
4. **Stage 4** (20 epochs): Fine-tuning - polish predictions

**Loss Weight Strategy**: Direction weight = 5.0 (5x emphasis over other tasks)

### 4. **Feature Engineering for Forex**
Comprehensive feature set optimized for currency markets:
- **Multi-timeframe features**: 30min, 1H, 4H, 1D aggregations
- **Extended technical indicators**: Multiple MACD, Bollinger bands with various deviations
- **Market regime detection**: Volatility-based regime identification
- **Session features**: Asian, European, US session indicators
- **Microstructure**: High-frequency patterns with lookbacks up to 200 periods

### 5. **Model Architecture Optimization**
**Temporal Fusion Transformer** (Primary):
- Hidden dimension: 512 (increased capacity)
- Layers: 10 (deeper for complex patterns)
- Heads: 16 (more attention patterns)
- Sequence length: 192 (48 hours context)

**Key advantages**:
- Handles long sequences efficiently
- Built-in attention for important time points
- Quantile regression for uncertainty

### 6. **Data Handling for 20 Years**
- **Sequence length**: 192 (48 hours of 15-min bars)
- **Forecast horizon**: 8 (2 hours ahead)
- **Batch size**: 128 with forced balancing
- **Train/Val/Test**: 70/15/15 split (time-based)

### 7. **Early Stopping with Collapse Detection**
- Monitors both validation loss AND class distribution
- Triggers if >80% predictions fall into one class
- Quick response (3 epochs patience) to collapse
- Longer patience (25 epochs) for performance

## Expected Improvements

### Direction Accuracy Targets:
- **Overall Accuracy**: >55% (challenging for 4-class)
- **Balanced Accuracy**: >50% (equal performance across classes)
- **Per-Class F1**: >0.45 for all classes
- **Prediction Entropy**: >1.2 (out of max ~1.39 for 4 classes)
- **No Class Collapse**: All classes predicted >15% of time

### Training Stability:
- Smooth loss curves without oscillation
- Consistent improvement across stages
- No sudden accuracy drops
- Gradual entropy decrease (not cliff)

## Monitoring Checklist

During training, monitor these metrics every epoch:
1. **Class prediction distribution** (should stay roughly 25% each)
2. **Prediction entropy** (should stay above 1.0)
3. **Per-class precision/recall** (should be balanced)
4. **Confusion matrix** (check for single-row dominance)
5. **Loss component weights** (ensure direction loss dominates)

## Quick Start Commands

```bash
# Train with optimized config
python scripts/train.py --config config_optimized.yaml

# Monitor training (in another terminal)
tensorboard --logdir outputs/logs

# Analyze results
python scripts/analyze_optimized_enhanced.py --model outputs/models/optimized_system_*/
```

## Troubleshooting

If experiencing class collapse:
1. Increase `entropy_regularization_weight` to 0.2
2. Increase `distribution_matching_weight` to 0.7
3. Increase `logit_temperature_start` to 3.0
4. Reduce initial learning rate by 50%
5. Ensure `force_batch_balance` is true

If accuracy is low but balanced:
1. Increase model capacity (hidden_dim, num_layers)
2. Add more feature engineering
3. Adjust direction thresholds based on data analysis
4. Increase training epochs
5. Try ensemble of multiple models

This configuration represents a comprehensive approach to maximizing forex direction prediction accuracy while maintaining robust, balanced predictions across all market conditions.