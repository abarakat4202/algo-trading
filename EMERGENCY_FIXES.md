# Emergency Anti-Collapse Fixes

**Status**: CATASTROPHIC COLLAPSE - Model predicting 100% single class
**Loss**: Diverging (0.47 → 2.70 in 10 epochs)
**Action**: Emergency intervention required

---

## Observed Issues

1. **100% Single-Class Predictions** - Model alternates between predicting only DOWN, NEUTRAL, or UP
2. **Loss Divergence** - Training loss increasing instead of decreasing
3. **Zero Entropy** - Complete prediction collapse
4. **MCC = 0** - No useful learning happening
5. **Balanced Accuracy = 0.3333** - Exactly random performance

---

## Root Cause Analysis

The Phase 1 anti-collapse features were **TOO AGGRESSIVE**:

1. **CB-Focal Loss** - May be causing gradient instability
2. **High Entropy Regularization (0.4)** - Could be fighting with the main loss
3. **Distribution Matching (0.5)** - Adding conflicting gradient signals
4. **Multi-Stage Training** - Training only direction first amplifies collapse
5. **High Learning Rate (0.0002)** - Too large for this problem
6. **High Direction Loss Weight (3.5)** - Over-emphasizing unstable task
7. **Temperature Scaling (2.0)** - Softening logits too much initially

---

## Emergency Changes Applied

### 1. **Drastically Reduce Learning Rate**
```yaml
# BEFORE
learning_rate: 0.0002

# AFTER (50x reduction)
learning_rate: 0.00001
```

### 2. **Disable Multi-Stage Training**
```yaml
# BEFORE
use_multi_stage_training: true  # Direction-only first

# AFTER
use_multi_stage_training: false  # Train all tasks together
```

### 3. **Switch to Standard Focal Loss**
```yaml
# BEFORE
use_class_balanced_focal: true
cb_gamma: 2.5

# AFTER
use_focal_loss: true
focal_gamma: 1.5  # Lower gamma
use_class_balanced_focal: false
```

### 4. **Reduce Regularization Strength**
```yaml
# BEFORE
entropy_regularization_weight: 0.4
use_distribution_matching: true
distribution_matching_weight: 0.5

# AFTER
entropy_regularization_weight: 0.1
use_distribution_matching: false
```

### 5. **Disable Temperature Scaling**
```yaml
# BEFORE
logit_temperature_start: 2.0
logit_norm_weight: 0.01

# AFTER
logit_temperature_start: 1.0  # No scaling
logit_norm_weight: 0.0  # Disabled
```

### 6. **Reduce Direction Loss Weight**
```yaml
# BEFORE
loss_weights:
  direction: 3.5

# AFTER
loss_weights:
  direction: 1.0  # Equal weight with OHLC
```

### 7. **Reduce Weight Decay**
```yaml
# BEFORE
weight_decay: 0.01

# AFTER
weight_decay: 0.001
```

---

## Rationale

The original Phase 1 approach assumed:
- Higher LR would help minority classes learn faster
- Strong regularization would prevent collapse
- Multi-stage training would focus learning

**REALITY**:
- Higher LR + strong regularization = **gradient chaos**
- Direction-only training = **amplifies imbalance**
- Too many competing objectives = **no convergence**

---

## Expected Results After Emergency Fixes

### What Should Happen:
1. **Loss decreases** instead of increasing
2. **Gradual diversity** - predictions spread across classes over epochs
3. **Slower but stable** learning
4. **Entropy increases** from 0 to >0.5 after 10-20 epochs

### Success Criteria (Relaxed):
- Loss decreasing for 5+ consecutive epochs
- At least 2 classes predicted by epoch 10
- Entropy > 0.3 by epoch 20
- Balanced accuracy > 0.40 by epoch 30

---

## If Emergency Fixes Don't Work

Try in this order:

### Option 1: Binary Classification
```yaml
direction_classification: "binary"  # UP vs DOWN only
```

### Option 2: Even Lower LR
```yaml
learning_rate: 0.000005  # Half again
```

### Option 3: Disable Balanced Sampling
```yaml
use_balanced_sampling: false  # Let class weights handle imbalance
```

### Option 4: Simple Cross-Entropy
```yaml
use_focal_loss: false  # Use basic CE loss
use_entropy_regularization: false
```

### Option 5: Smaller Model
```yaml
hidden_dim: 192  # Half size
num_layers: 4
```

---

## Monitoring Commands

```bash
# Watch for loss trend
grep "Train Loss:" logs/*.log | tail -20

# Check class predictions
grep "Predictions:" logs/*.log | tail -20

# Monitor entropy
grep "Prediction Entropy:" logs/*.log | tail -20
```

---

## Next Steps

1. **Stop current training** (already at epoch 11, clearly diverging)
2. **Apply emergency fixes** (done)
3. **Restart training** with new config
4. **Monitor first 10 epochs closely**:
   - If loss still increases → Option 1 (binary classification)
   - If loss decreases but collapse → Option 2 (lower LR)
   - If loss decreases and diversity improves → Continue to 50 epochs

---

**Critical**: The Phase 1 approach was based on assumptions that proved incorrect. These emergency fixes return to a more conservative baseline while keeping some anti-collapse features (focal loss, entropy reg, label smoothing).
