# Iteration 2: Small TFT with Proven Fixes

**Date**: 2025-10-10  
**Status**: Ready to Run  
**Goal**: Improve accuracy beyond SimpleLSTM's 53% while maintaining NO COLLAPSE

---

## Strategy

### Iteration 1 Results (SimpleLSTM):
- ✅ **No collapse**: 60/40 class split maintained
- ✅ **Stable learning**: Loss decreasing steadily
- ⚠️ **Weak accuracy**: ~53% (barely above random 50%)
- ⚠️ **Low MCC**: 0.065 (weak correlation)

### Iteration 2 Goal:
- ✅ **Maintain** no-collapse (keep all working fixes)
- 🎯 **Improve** accuracy to 55-60%
- 🎯 **Increase** MCC to 0.10-0.15
- 🎯 **Better** pattern recognition with attention mechanism

---

## Configuration Changes

### Model: Small TFT (vs Large TFT that collapsed)

| Component | Large TFT (Failed) | Small TFT (Iter 2) | Ratio |
|-----------|-------------------|-------------------|-------|
| Hidden Dim | 384 | **128** | 3x smaller |
| Num Layers | 8 | **2** | 4x shallower |
| Num Heads | 12 | **4** | 3x fewer |
| Num Quantiles | 5 | **3** | Simpler |
| Parameters | ~60M | **~2-3M** | 20-30x smaller |
| Learning Rate | 0.00008 | **0.0001** | Same as working LSTM |

### Keep All Working Fixes:
```yaml
✅ Binary classification
✅ direction_threshold: 0.0003
✅ use_balanced_sampling: false
✅ use_focal_loss: false
✅ use_multi_stage_training: false
✅ learning_rate: 0.0001
✅ weight_decay: 0.001
✅ batch_size: 64
✅ sequence_length: 128
✅ label_smoothing: 0.01
✅ No entropy reg, no distribution matching
```

### Re-Enable for TFT:
```yaml
use_quantile_loss: true  # TFT outputs quantiles (SimpleLSTM doesn't)
```

---

## Expected Results

### Optimistic Scenario (Small TFT Works):
```
Epoch 20-30:
  Direction Accuracy: 55-58%
  Balanced Accuracy: 56-59%
  MCC: 0.10-0.15
  Predictions: 50-60% DOWN, 40-50% UP (diverse)
  Loss: Decreasing steadily
```

### Pessimistic Scenario (TFT Still Struggles):
```
Epoch 10-20:
  Direction Accuracy: ~52-53% (same as LSTM)
  Small collapse possible (but less severe)
  May need further tuning
```

### Worst Case Scenario (Collapse Returns):
```
If 100% single-class predictions return:
→ TFT architecture fundamentally incompatible
→ Stick with SimpleLSTM
→ Focus on feature engineering instead
```

---

## Run Commands

### Start Iteration 2 Training:
```bash
# Config is already updated for small TFT
python3 main.py train --config config_optimized.yaml
```

### Monitor for Collapse:
```bash
# Watch predictions (should stay diverse)
tail -f logs/*.log | grep "Predictions:"

# Should show mix like: DOWN=2000-2500, UP=1700-2200
# NOT: DOWN=0, UP=4249 or DOWN=4249, UP=0
```

### Monitor for Improvement:
```bash
# Watch balanced accuracy
tail -f logs/*.log | grep "Balanced Accuracy"

# Target: >0.55 by epoch 20, >0.58 by epoch 40
```

---

## Success Criteria for Iteration 2

Must achieve within 50 epochs:

| Metric | Minimum | Target | Stretch |
|--------|---------|--------|---------|
| No Collapse | 30-70% split | ✅ Required | - |
| Direction Acc | >53% | >55% | >58% |
| Balanced Acc | >0.53 | >0.56 | >0.60 |
| MCC | >0.07 | >0.12 | >0.20 |
| Stability (last 5 epochs) | <3% std | <2% std | <1% std |

**Pass Criteria**: Meet all minimum + 2/4 targets

---

## Rollback Plan

If small TFT fails:

### Option A: Boost SimpleLSTM
```yaml
simple_lstm:
  hidden_size: 256  # Double
  num_layers: 3     # Add layer
  learning_rate: 0.0002
```

### Option B: Hybrid LSTM-Attention
```yaml
simple_lstm:
  hidden_size: 128
  use_self_attention: true  # Add attention layer
  attention_heads: 4
```

### Option C: Feature Engineering Focus
- Keep SimpleLSTM at 53%
- Invest in better features instead of models
- May be hitting data quality ceiling

---

## Risk Assessment

### Low Risk (Model Size):
- 2-3M parameters vs 60M
- 20-30x smaller than failing configuration
- Should not instantly overfit like large TFT

### Medium Risk (Architecture):
- TFT is complex (attention, VSN, gates)
- May still struggle with binary classification
- Could collapse if components interact badly

### Mitigation:
- Start with just 10 epochs (smoke test)
- If collapse seen in first 5 epochs → abort
- If stable → continue to 50 epochs

---

## Timeline

**SimpleLSTM** (Iteration 1): ~40 minutes remaining  
**Small TFT** (Iteration 2): ~30-40 minutes (50 epochs)  
**Total Iteration Time**: ~1.5 hours

**If both succeed**: Ready to scale to 10-year data (~5-10 hours training)

---

**Next Action: Wait for SimpleLSTM completion, then launch small TFT.**
