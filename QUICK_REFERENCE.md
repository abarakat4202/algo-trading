# Quick Reference Card - Anti-Collapse Solution

## 🎯 THE FIX (4 Critical Changes)

### 1. Fix Binary Threshold Bug ⭐⭐⭐⭐⭐
```python
# utils/target_utils.py line 50-59
if scheme == 'binary':
    if future_return > threshold:  # ← NOW USES THRESHOLD!
        return 1  # UP
    elif future_return < -threshold:
        return 0  # DOWN
```

### 2. Lower Threshold ⭐⭐⭐⭐⭐
```yaml
# config_optimized.yaml
direction_threshold: 0.0003  # Was 0.0015
# Result: 14.5K samples instead of 1.8K
```

### 3. Binary Classification ⭐⭐⭐⭐
```yaml
direction_classification: binary  # Was ternary
# Result: 47% DOWN, 53% UP (balanced!)
```

### 4. Small Model ⭐⭐⭐⭐
```yaml
# Use SimpleLSTM (320K) or Small TFT (2.2M)
# NOT Large TFT (60M) - causes instant collapse
```

---

## ✅ RESULTS

Before: 100% single-class (collapse)  
After: 60% DOWN, 40% UP (stable)  
Accuracy: 53% (above random 50%)  

---

## 🚀 RUN TRAINING

```bash
python3 main.py train --config config_optimized.yaml
```

Monitor:
```bash
tail -f logs/*.log | grep "Predictions:"
# Should show: DOWN=2000-2700, UP=1500-2200
```

---

## 📚 DOCUMENTATION

**Start Here**: README_ANTI_COLLAPSE_PROJECT.md  
**Full Solution**: COMPLETE_ANTI_COLLAPSE_SOLUTION.md  
**Results**: SUCCESS_NO_COLLAPSE.md  
**Total Docs**: 15 files, 148KB

---

## 🔧 TROUBLESHOOTING

**If collapse returns**:
1. `rm -rf cache/features/*.pkl` (regenerate labels)
2. Verify `direction_threshold: 0.0003` in config
3. Verify `direction_classification: binary`
4. Check `utils/target_utils.py` has threshold fix

**If accuracy stays at 50%**:
1. Try 100 epochs (more training)
2. Increase model size (256 hidden, 3 layers)
3. Better features (multi-timeframe)
4. May be noise ceiling (acceptable)

---

**PRIMARY OBJECTIVE ACHIEVED** ✅
