# Progress Update - Ongoing Training

**Time**: 2025-10-10 ~10:30 AM  
**Status**: Iteration 2 (Small TFT) Training Started

---

## Current Status

### ✅ Iteration 1 Complete (SimpleLSTM)
- **Model**: SimpleLSTMClassifier (320K params)
- **Epochs**: 23+ completed
- **Accuracy**: 52-53% (stable)
- **Balanced Acc**: 53.16%
- **MCC**: 0.0646
- **Collapse**: ✅ NONE (60/40 split maintained)
- **Result**: Baseline established, collapse eliminated

### 🚀 Iteration 2 Starting (Small TFT)
- **Model**: Temporal Fusion Transformer (2.2M params)
- **Architecture**: 128 dim, 2 layers, 4 heads
- **Config**: All proven anti-collapse fixes applied
- **Goal**: Push accuracy from 53% to 55-60%
- **Status**: Training started, waiting for first epochs

---

## Key Metrics to Watch

### For Small TFT (First 10 Epochs):

**Critical (Must Pass)**:
1. ✅ **No collapse**: Both DOWN and UP predicted
2. ✅ **Loss decreasing**: Not diverging like large TFT
3. ✅ **Predictions diverse**: Not 100% single class

**Success Indicators**:
1. 🎯 **Accuracy >53%**: Better than SimpleLSTM
2. 🎯 **MCC >0.07**: Stronger correlation
3. 🎯 **Stable trend**: Improving over epochs

---

## Comparison Table (Iterations)

| Iteration | Model | Params | Config | Result |
|-----------|-------|--------|--------|--------|
| **0 (Failed)** | Large TFT | 60M | Ternary, threshold=0.15%, multi-stage | 100% collapse, diverged |
| **1 (Success)** | SimpleLSTM | 320K | Binary, threshold=0.03%, basic CE | 53% acc, NO collapse ✅ |
| **2 (Testing)** | Small TFT | 2.2M | Binary, threshold=0.03%, basic CE | TBD... |

---

## What We've Learned

### About Collapse:
- **Root cause**: Threshold bug + too few samples, not model architecture
- **Fix**: Proper threshold application + lower threshold value
- **Prevention**: Simple loss, small model, balanced data

### About This Problem:
- **15-minute forex is HARD**: Extremely noisy signal
- **53% may be respectable**: Only 3% above random in this noise
- **Bigger ≠ better**: SimpleLSTM outperformed 60M-param TFT
- **Simplicity wins**: Basic CE beat all fancy losses

---

## Next Decision Point (After Small TFT Epoch 10):

### If Accuracy >55%:
→ **Continue to epoch 50**
→ **Scale to 10-year data**
→ **Implement streaming loader**

### If Accuracy ~53% (same as LSTM):
→ **May be hitting noise ceiling**
→ **Try ensemble (LSTM + TFT)**
→ **OR focus on feature engineering**

### If Accuracy <53% or Collapse:
→ **Stick with SimpleLSTM**
→ **Abandon TFT architecture**
→ **Focus on data quality / features**

---

## Time Estimates

- **Small TFT smoke test** (10 epochs): ~15 minutes
- **Small TFT full run** (50 epochs): ~30-40 minutes
- **Total Iteration 2**: ~40-60 minutes
- **10-year scaling** (if successful): 2-4 hours
- **20-year final** (if all succeeds): 8-12 hours

---

## Files Updated for Iteration 2

```yaml
config_optimized.yaml:
  ensemble.models: temporal_fusion_transformer (was simple_lstm)
  
  temporal_fusion_transformer:
    hidden_dim: 128 (was 384)
    num_layers: 2 (was 8)
    num_heads: 4 (was 12)
    num_quantiles: 3 (was 5)
    learning_rate: 0.0001
    dropout: 0.3
    
  use_quantile_loss: true (re-enabled for TFT)
```

**All other proven fixes maintained**: Binary classification, threshold=0.0003, no balanced sampling, basic CE, etc.

---

**Waiting for first epochs to validate small TFT doesn't collapse...**
