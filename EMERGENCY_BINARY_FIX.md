# Emergency Binary Classification Fix

**Status**: STILL COLLAPSING - Applying nuclear option
**Problem**: Model predicts 100% single class even with emergency fixes
**Solution**: Switch to BINARY classification + smallest viable model

---

## Changes Applied

### 1. **Binary Classification** (Nuclear Option)
```yaml
# BEFORE
direction_classification: "ternary"  # 3 classes: DOWN, NEUTRAL, UP

# AFTER
direction_classification: "binary"  # 2 classes: DOWN, UP
direction_threshold: 0.0015  # Slightly higher to filter noise
```

**Rationale**: 
- Ternary with imbalanced NEUTRAL class (57.5%) is too hard
- Binary UP vs DOWN is the simplest possible problem
- Removes the problematic NEUTRAL class entirely

### 2. **Much Smaller Model**
```yaml
# BEFORE
hidden_dim: 384
num_heads: 12
num_layers: 8
sequence_length: 256

# AFTER
hidden_dim: 256  # 33% smaller
num_heads: 8     # 33% fewer
num_layers: 4    # 50% shallower
sequence_length: 128  # 50% shorter
batch_size: 64   # Smaller batches
```

**Rationale**: Large model overfits to majority class instantly

### 3. **Disable Balanced Sampling**
```yaml
# BEFORE
use_balanced_sampling: true

# AFTER
use_balanced_sampling: false  # Let loss handle imbalance only
```

**Rationale**: Balanced sampling may be breaking temporal order

### 4. **Simple Cross-Entropy Loss**
```yaml
# BEFORE
use_focal_loss: true
use_class_balanced_focal: false

# AFTER
use_focal_loss: false  # Basic CE with class weights
use_class_balanced_focal: false
```

**Rationale**: All advanced losses proved unstable

### 5. **Disable ALL Regularization**
```yaml
# BEFORE
use_entropy_regularization: true
entropy_regularization_weight: 0.1
use_label_smoothing: true
label_smoothing_factor: 0.05

# AFTER
use_entropy_regularization: false  # Completely off
entropy_regularization_weight: 0.0
label_smoothing_factor: 0.01  # Minimal
```

**Rationale**: Any extra regularization causes instability

### 6. **Adjusted Learning Rate**
```yaml
# BEFORE
learning_rate: 0.00001  # Too slow

# AFTER
learning_rate: 0.00005  # 5x faster but still conservative
weight_decay: 0.0001    # Minimal
```

---

## Simplified Architecture

**What's Active Now** (Absolute Minimum):
- ✅ Binary classification (UP vs DOWN only)
- ✅ Basic cross-entropy loss with class weights
- ✅ Small model (256 dim, 4 layers, 8 heads)
- ✅ Short sequences (128 timesteps)
- ✅ Simple temporal ordering (no balanced sampling)
- ✅ Minimal label smoothing (0.01)
- ✅ Conservative learning rate (0.00005)

**Everything Else Disabled**:
- ❌ Ternary classification
- ❌ Focal loss (all variants)
- ❌ Balanced sampling
- ❌ Entropy regularization
- ❌ Distribution matching
- ❌ Temperature scaling
- ❌ Multi-stage training
- ❌ Heavy dropout
- ❌ Long sequences (256)

---

## Expected Results

### Binary Classification Stats:
- **Classes**: 2 (DOWN, UP)
- **Target Distribution**: ~46% DOWN, ~54% UP (from removing NEUTRAL)
- **Random Baseline**: 50%
- **Minimal Success**: >55% accuracy with both classes predicted

### Success Criteria (Relaxed for Binary):
1. **Loss Decreasing**: Must go down, not up
2. **Both Classes Predicted**: By epoch 5
3. **Accuracy >55%**: Better than random by epoch 20
4. **Balanced Accuracy >0.50**: Slight edge by epoch 30

---

## If This Still Fails

### Last Resort Options:

**Option 1**: Even Tinier Model
```yaml
hidden_dim: 128
num_layers: 2
sequence_length: 64
```

**Option 2**: Much Higher LR (risk divergence)
```yaml
learning_rate: 0.0001  # 10x current
```

**Option 3**: Completely Different Approach
- Use simple LSTM instead of Transformer
- Use logistic regression on hand-crafted features
- Switch to time-series specific model (Prophet, etc.)

**Option 4**: Check Data Quality
```python
# Verify labels aren't corrupted
import pandas as pd
df = pd.read_csv('data/raw/xauusd_15m_1year2024.csv')
returns = df['close'].pct_change()
print(returns.describe())
print((returns > 0.0015).sum(), (returns < -0.0015).sum())
```

---

## Monitoring

```bash
# Check binary class distribution in targets
grep "Target Creation" logs/*.log | tail -5

# Watch predictions
grep "Predictions:" logs/*.log | tail -10

# Verify loss trend
grep "Train Loss:" logs/*.log | tail -20
```

---

## Critical Success Indicators

**Within 5 epochs**, you MUST see:
1. Train loss < 0.65 (below binary CE baseline)
2. Both DOWN and UP predicted (not 100% single class)
3. Val accuracy > 52% (barely above random)

**If NOT**, the problem is deeper than configuration:
- Data quality issue
- Label generation bug
- Model architecture fundamentally wrong
- PyTorch/CUDA version incompatibility

---

**This is the absolute simplest configuration possible while keeping the core architecture.** If this fails, the problem is not in hyperparameters.
