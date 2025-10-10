# Phase 1: Critical Anti-Collapse Fixes - Implementation Summary

**Date**: 2025-10-10  
**Status**: Implemented, Ready for Testing

---

## Changes Implemented

### 1. DirectionHead Enhancements (`utils/model_utils.py`)

#### Added Features:
- **Label Smoothing**: Default 0.05 (5% smoothing) to prevent overconfidence
- **Increased Dropout**: Minimum 0.3 for direction head (up from 0.1-0.15)
- **Temperature Scaling**: Default 1.5→1.8, with scheduled decay
- **LDAM-Inspired Margins**: Class-dependent margins ∝ n_i^{-1/4} for minority classes
- **Weight Normalization**: Applied to final classification layer for stable boundaries
- **Margin Update Method**: `update_class_margins()` to adjust based on class frequency

#### Key Code Changes:
```python
# Increased base dropout
base_dropout = max(dropout, 0.3)

# Label smoothing
self.label_smoothing = float(training_cfg.get('label_smoothing', 0.05))

# Margins for minority classes
self.use_margins = bool(training_cfg.get('use_direction_margins', True))
self.margin_scale = float(training_cfg.get('direction_margin_scale', 0.3))

# Weight normalization
self.use_weight_norm = bool(training_cfg.get('use_direction_weight_norm', True))

# Temperature scaling
self.temperature_scaling = float(training_cfg.get('temperature_scaling', 1.5))
```

---

### 2. Loss Function Improvements (`config_optimized.yaml`)

#### Changed Settings:
```yaml
# BEFORE
use_focal_loss: true
focal_gamma: 1.2
use_class_balanced_focal: false
entropy_regularization_weight: 0.2
use_distribution_matching: false

# AFTER (Phase 1)
use_focal_loss: false
focal_gamma: 2.0  # Not used, but increased for reference
use_class_balanced_focal: true  # ENABLED CB-Focal
cb_beta: 0.9999
cb_gamma: 2.5  # Stronger focus on hard examples
entropy_regularization_weight: 0.4  # DOUBLED
use_distribution_matching: true  # ENABLED
distribution_matching_weight: 0.5
```

#### Rationale:
- **Class-Balanced Focal Loss**: Uses effective number of samples to prevent majority class domination
- **Higher Gamma**: Stronger down-weighting of easy examples
- **Entropy Regularization**: Encourages diverse predictions (max entropy = uniform distribution)
- **Distribution Matching**: KL divergence penalty to match target distribution (uniform)

---

### 3. Training Hyperparameters

#### Learning & Regularization:
```yaml
# BEFORE
learning_rate: 0.00008
weight_decay: 0.025
batch_size: 64
gradient_clip_norm: 1.0

# AFTER
learning_rate: 0.0002  # 2.5x increase for faster learning
weight_decay: 0.01  # Reduced to allow larger updates
batch_size: 128  # 2x increase for stable gradients
gradient_clip_norm: 2.0  # Increased to allow larger updates
```

#### Temperature Scheduling:
```yaml
# BEFORE
logit_temperature_start: 1.5
logit_temperature_end: 1.0
logit_temperature_decay_epochs: 15

# AFTER
logit_temperature_start: 2.0  # Higher initial softening
logit_temperature_end: 1.0
logit_temperature_decay_epochs: 15
logit_norm_weight: 0.01  # Increased penalty on large logits
```

---

### 4. Early Stopping

```yaml
# BEFORE
collapse_threshold: 0.90  # Allow 90% single class

# AFTER
collapse_threshold: 0.80  # Stricter: stop if 80% single class
```

---

### 5. Anti-Collapse Features Summary

| Feature | Status | Impact | Risk |
|---------|--------|--------|------|
| CB-Focal Loss | ✅ Enabled | High | Low |
| Label Smoothing (0.05) | ✅ Enabled | Medium | Low |
| Entropy Regularization (0.4) | ✅ Increased | High | Low |
| Distribution Matching | ✅ Enabled | High | Low |
| Temperature Scheduling (2.0→1.0) | ✅ Enhanced | Medium | Low |
| Increased Dropout (0.3) | ✅ Enabled | Medium | Low |
| Higher Learning Rate (0.0002) | ✅ Applied | High | Medium |
| Larger Batch Size (128) | ✅ Applied | Medium | Low (memory) |
| Class Margins (LDAM) | ⚠️ Implemented but not active* | Medium | Low |
| Weight Normalization | ⚠️ Implemented but not active* | Low | Low |

\* *Note: Margins require targets passed to forward(), which models don't currently do. Can be activated in future phase if needed.*

---

## Expected Improvements

### Collapse Prevention:
1. **CB-Focal Loss**: Automatically reweights classes based on effective sample count
2. **Entropy Regularization**: Direct penalty on low-entropy predictions
3. **Distribution Matching**: Forces batch-average predictions toward uniform distribution
4. **Label Smoothing**: Prevents overconfidence on single class
5. **Temperature Scaling**: Softens decision boundaries early, then sharpens

### Training Stability:
1. **Higher LR + Larger Batch**: Faster convergence with stable gradients
2. **Reduced Weight Decay**: Allows model to learn minority classes better
3. **Increased Gradient Clip**: Permits larger updates when needed
4. **Dropout 0.3**: Prevents overfitting to majority class features

---

## Testing Plan

### Baseline Run (Current Config - BEFORE Phase 1):
```bash
# Temporarily revert config to old settings
# Run 30 epochs
python main.py train --config config_optimized.yaml
```

**Metrics to Capture**:
- Epoch-by-epoch direction accuracy (train/val)
- Balanced accuracy, macro F1, MCC
- Predicted class distribution per epoch
- Entropy trend
- First epoch of collapse (if any)
- Confusion matrices

### Phase 1 Run (With Changes):
```bash
# Use updated config
python main.py train --config config_optimized.yaml
```

**Expected Outcomes**:
1. ✅ **No Collapse**: Predicted class ratio stays 30-70% throughout training
2. ✅ **Higher Entropy**: Validation entropy > 0.8 (ternary: max ≈ 1.1)
3. ✅ **Stable Accuracy**: Less variance epoch-to-epoch
4. ✅ **Better Balanced Metrics**: Higher balanced accuracy and MCC
5. ✅ **Diverse Predictions**: All classes represented in val set

---

## Rollback Plan

If Phase 1 causes issues:
```bash
# Revert config changes
git checkout config_optimized.yaml

# Or disable specific features
use_class_balanced_focal: false
use_distribution_matching: false
entropy_regularization_weight: 0.2
learning_rate: 0.00008
```

---

## Next Steps (Phase 2)

If Phase 1 succeeds:
1. **Add per-epoch confusion matrix logging**
2. **Save best checkpoint by balanced_accuracy** (not just loss)
3. **Implement automatic mitigation triggers** on collapse detection
4. **Test with higher learning rates** (0.0003-0.0005)
5. **Experiment with OneCycleLR** scheduler
6. **Scale to 10-year data** with streaming loader

If Phase 1 shows partial improvement:
1. **Tune CB-Focal beta/gamma** parameters
2. **Adjust temperature schedule** (start higher, decay faster)
3. **Increase entropy weight** to 0.5-0.6
4. **Try LDAM Loss** instead of CB-Focal
5. **Implement margin activation** in model forward pass

---

## Success Criteria (Reminder)

Must achieve ALL of the following:
- ✅ **No Collapse**: Class ratio 30-70% for last 5 epochs
- ✅ **High Accuracy**: Val direction accuracy > baseline + 5%
- ✅ **Stability**: Direction acc std < 2% over last 5 epochs
- ✅ **Entropy**: Val entropy > 0.8 consistently
- ✅ **Balanced**: Balanced accuracy > 0.60 and MCC > 0.30

---

**End of Phase 1 Summary**
