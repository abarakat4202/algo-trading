# Deep Dive Report: Direction Classification & Class Collapse Prevention

**Date**: 2025-10-10  
**Objective**: Maximize validation direction accuracy while preventing class collapse

---

## 1. COMPREHENSIVE FACTOR ANALYSIS

### 1.1 Data & Labels
**Current State**:
- **Dataset**: `xauusd_15m_1year2024.csv` (1-year 15-minute bars)
- **Available Data**: 1yr, 5yr, 10yr files exist in `data/raw/`
- **Direction Scheme**: Ternary classification (`direction_classification: "ternary"`)
- **Thresholds**: 
  - `direction_threshold: 0.001` (0.1% price move)
  - `strong_direction_threshold: 0.001`
  - `weak_direction_threshold: 0.0003`
- **Splits**: Train 72%, Val 18%, Test 10% (time-based, no shuffling) ✅
- **Sequence Length**: 256 timesteps

**Issues**:
- Very small threshold (0.1%) may create noisy labels in sideways markets
- Ternary scheme may not capture enough granularity for 15m forex data
- 1-year data insufficient for 20-year target

**Recommendations**:
1. ✅ **Keep time-based splits** (no leakage)
2. **Increase threshold** to 0.0015-0.002 to reduce label noise
3. **Consider binary scheme** for initial anti-collapse testing (easier to balance)
4. **Implement streaming loader** for 10-year/20-year data
5. **Add dead-zone filtering** for near-zero returns

---

### 1.2 Sampler & Batch Construction
**Current State**:
- **Balanced Sampling**: `use_balanced_sampling: true`
- **Sampler Type**: `balanced` (from `utils/sampling_utils.py`)
- **Batch Size**: 64 (TFT), 72 (MT), 80 (HLSTM)
- **Curriculum Learning**: Disabled (`use_curriculum_learning: false`)

**Issues**:
- Balanced sampling may break temporal order if not carefully implemented
- Small batch sizes (64-80) may not provide stable gradient estimates for imbalanced classes

**Recommendations**:
1. ✅ **Keep balanced sampling** but verify temporal order is preserved
2. **Increase batch size** to 128-256 if memory allows (better gradient stability)
3. **Use cost-sensitive loss** as primary anti-collapse tool (not random rebalancing)
4. **Disable MixUp/CutMix** (breaks temporal structure)

---

### 1.3 Loss Function
**Current State**:
- **Primary Loss**: Focal Loss (`use_focal_loss: true`)
- **Focal Parameters**: α=1.0, γ=1.2 (lower γ than typical)
- **Loss Weights**: direction=3.5, ohlc=1.0, volatility=0.3
- **Entropy Regularization**: Enabled (`entropy_regularization_weight: 0.2`)
- **Distribution Matching**: Disabled
- **Temperature Scaling**: Static 1.2, scheduled decay enabled
- **Advanced Losses Available**: LDAM, Balanced Softmax, CB-Focal, Asymmetric

**Issues**:
- **Low focal γ=1.2**: May not sufficiently down-weight easy examples
- **No class weight updates**: Focal alpha is static (1.0)
- **Distribution matching disabled**: Could help prevent collapse

**Recommendations**:
1. **Increase focal γ** to 2.0-2.5 for stronger focus on hard examples
2. **Enable CB-Focal or Balanced Softmax** for better class-aware weighting
3. **Enable distribution matching** with uniform target
4. **Use scheduled temperature** (start high 2.0, decay to 1.0 over 15 epochs)
5. **Increase entropy weight** to 0.3-0.5

---

### 1.4 DirectionHead Architecture
**Current State** (`utils/model_utils.py:96-400`):
- **Architectures**: MLP, Attention, Residual, Hybrid
- **Current**: Hybrid (default)
- **Features**: Feature weighting, temperature scaling, logit centering
- **Missing**: Label smoothing, explicit margins (ArcFace/LDAM-style), stronger dropout schedule

**Issues**:
- No explicit margin-based regularization in forward pass
- No label smoothing at head level
- Dropout schedule may be too aggressive (decreasing by 0.5^i)

**Recommendations**:
1. **Add additive margin** to logits for minority classes (LDAM-inspired)
2. **Add label smoothing** (0.05-0.1) in head's forward pass
3. **Tune dropout**: Use consistent 0.2-0.3 dropout across layers
4. **Add weight normalization** to final classification layer
5. **Increase temperature_scaling** default to 1.5-2.0 initially

---

### 1.5 Optimizer & Scheduler
**Current State**:
- **Optimizer**: AdamW
- **Base LR**: 0.00008 (TFT), 0.00008 (MT), 0.000008 (HLSTM)
- **Weight Decay**: 0.025 (TFT), 0.015 (MT), 0.02 (HLSTM)
- **Scheduler**: CosineAnnealingWarmRestarts
- **Warmup**: 10 epochs
- **Gradient Clipping**: 1.0
- **Gradient Accumulation**: 2 steps

**Issues**:
- Very low learning rates may cause slow convergence and early saturation
- No adaptive LR for direction head specifically

**Recommendations**:
1. **Increase LR** to 0.0001-0.0003 for faster initial learning
2. **Use OneCycleLR** instead of CosineAnnealing for better convergence
3. **Separate head LR**: Use 0.3x base LR for direction head (already done, but could be 0.5x)
4. **Increase gradient clip** to 2.0-5.0 to allow larger updates when needed
5. **Reduce weight decay** to 0.005-0.01 to prevent overly conservative updates

---

### 1.6 Regularization
**Current State**:
- **Dropout**: 0.15 (TFT), 0.15 (MT), 0.20 (HLSTM)
- **Label Noise**: `label_noise_std: 0.003`
- **Augmentation**: Time-series noise (0.005), scaling ([0.95, 1.05])
- **SWA**: Enabled (`swa_start: 0.7`)

**Recommendations**:
1. **Increase direction head dropout** to 0.3-0.4
2. **Disable label noise** on direction (it's classification, not regression)
3. **Reduce augmentation noise** to 0.001-0.002 (too much noise harms classification)
4. ✅ **Keep SWA** for better generalization

---

### 1.7 Metrics & Monitoring
**Current State**:
- **Logged**: Loss, accuracy, balanced accuracy, F1, MCC
- **Collapse Detection**: In validation loop (entropy, dominant class ratio)
- **Early Stopping**: Monitors `balanced_accuracy`, collapse threshold 0.90, patience 5

**Missing**:
- Per-class F1 scores
- Confusion matrix logging per epoch
- Logit calibration metrics (ECE/Brier)
- Moving averages (EMA) for stability tracking
- Best checkpoint by direction accuracy (currently by loss)

**Recommendations**:
1. **Log confusion matrix** every epoch
2. **Log per-class F1, precision, recall**
3. **Track predicted class ratio** (should stay 30-70%)
4. **Save checkpoint by best balanced_accuracy** (not just loss)
5. **Add EMA tracking** (5-epoch window) for stability

---

### 1.8 Early Stopping & Collapse Detection
**Current State** (`utils/training_utils.py`):
- **Enabled**: `patience: 20`, `min_delta: 0.0005`
- **Monitor**: `balanced_accuracy` (mode: max)
- **Collapse Detection**: threshold 0.90, patience 5 epochs
- **Min Epochs**: 15 warmup

**Issues**:
- Collapse threshold 0.90 is very high (allows 90% single-class)
- No automatic mitigations when collapse detected
- Only stops training, doesn't try to recover

**Recommendations**:
1. **Lower collapse threshold** to 0.80 (80% dominant class)
2. **Implement automatic mitigations**:
   - Increase class weights dynamically
   - Switch to CB-Focal/LDAM if not already
   - Increase temperature temporarily
   - Reduce direction loss weight temporarily
3. **Add entropy threshold**: Stop if entropy < 0.5 (near-uniform is 1.1 for ternary)
4. **Implement checkpoint reversion**: Reload best checkpoint and retry with adjusted hyperparams

---

### 1.9 Model Architecture
**Current State**:
- **Primary**: Temporal Fusion Transformer (TFT)
- **Hidden Dim**: 384
- **Num Heads**: 12
- **Num Layers**: 8
- **Sequence Length**: 256

**Issues**:
- Large model (384 dim, 8 layers) may be overfitting on 1-year data
- May need capacity for 20-year data

**Recommendations**:
1. ✅ **Keep current architecture** for now
2. **Monitor overfitting** closely with train/val gap
3. **Consider smaller model** (256 dim, 6 layers) for initial anti-collapse experiments
4. **Increase capacity** when scaling to 20-year data

---

## 2. COMPONENT INTERACTION MATRIX

### Positive Synergies ✅
| Component A | Component B | Why Synergistic |
|-------------|-------------|-----------------|
| Focal Loss | Class Weights | Focus on hard examples + balance classes |
| Entropy Reg | Distribution Matching | Both push for diverse predictions |
| Temperature Scaling | Label Smoothing | Both soften decision boundaries |
| Balanced Sampling | CB-Focal | Batch balance + effective sample weighting |
| Early Stopping (collapse) | Checkpoint Reversion | Detect + recover from collapse |
| SWA | Low LR | Averaging benefits from stable late-training |

### Negative Interactions ⚠️
| Component A | Component B | Why Harmful |
|-------------|-------------|-------------|
| MixUp/CutMix | Time-Series Data | Breaks temporal order and causality |
| Label Noise | Direction Classification | Adds noise to already noisy labels |
| High Dropout (>0.5) | Focal Loss | May prevent learning rare class features |
| Random Sampling | Temporal Dependencies | Destroys sequential structure |
| Very Low LR | Imbalanced Classes | Minority class gradients too weak to learn |
| High Temperature (>3.0) | Weak Gradients | Flattens gradients too much |

---

## 3. ACTIONABLE RECOMMENDATIONS (PRIORITIZED)

### Phase 1: Critical Fixes (Immediate)
1. **[CRITICAL] Enable CB-Focal or LDAM Loss**
   - Risk: Low | Impact: High
   - Replace standard Focal with Class-Balanced version
   - Set `use_class_balanced_focal: true`, `cb_beta: 0.9999`, `cb_gamma: 2.0`

2. **[CRITICAL] Increase Focal Gamma**
   - Risk: Low | Impact: High
   - Change `focal_gamma: 1.2` → `2.0` or `2.5`

3. **[CRITICAL] Enable Distribution Matching**
   - Risk: Low | Impact: High
   - Set `use_distribution_matching: true`, weight `0.5`

4. **[CRITICAL] Increase Entropy Regularization**
   - Risk: Low | Impact: Medium
   - Change `entropy_regularization_weight: 0.2` → `0.4`

5. **[HIGH] Add Margins to DirectionHead**
   - Risk: Medium | Impact: High
   - Implement LDAM-style additive margins in forward pass

### Phase 2: Architecture Improvements
6. **[HIGH] Add Label Smoothing**
   - Risk: Low | Impact: Medium
   - Add `label_smoothing: 0.08` in config
   - Implement in DirectionHead or loss function

7. **[MEDIUM] Increase Dropout in Direction Head**
   - Risk: Low | Impact: Medium
   - Use 0.3-0.4 dropout in head layers

8. **[MEDIUM] Adjust Temperature Schedule**
   - Risk: Low | Impact: Medium
   - Start at 2.0, decay to 1.0 over 15 epochs

### Phase 3: Training Dynamics
9. **[HIGH] Increase Learning Rate**
   - Risk: Medium | Impact: High
   - Boost base LR to 0.0002-0.0003
   - Monitor for instability

10. **[MEDIUM] Switch to OneCycleLR**
    - Risk: Medium | Impact: Medium
    - Better convergence than CosineAnnealing
    - Set `scheduler: OneCycleLR`

11. **[MEDIUM] Increase Batch Size**
    - Risk: Low (memory) | Impact: Medium
    - Try 128 or 256 if GPU memory allows

### Phase 4: Monitoring & Checkpointing
12. **[HIGH] Save Best by Direction Accuracy**
    - Risk: None | Impact: High
    - Track best model by `balanced_accuracy`, not just `val_loss`

13. **[MEDIUM] Log Confusion Matrix**
    - Risk: None | Impact: Medium
    - Save per-epoch confusion matrices

14. **[MEDIUM] Implement Checkpoint Reversion**
    - Risk: Low | Impact: High
    - Reload best checkpoint on collapse detection

### Phase 5: Data Scaling
15. **[CRITICAL] Implement Streaming Loader**
    - Risk: Medium | Impact: Critical
    - Use 10-year file for initial scale test
    - Target 20-year data ultimately

16. **[MEDIUM] Adjust Label Thresholds**
    - Risk: Low | Impact: Medium
    - Test 0.15-0.2% threshold for cleaner labels

---

## 4. BASELINE EXPERIMENT PLAN

### Baseline Run (1-year data)
**Goal**: Capture current collapse behavior before changes

**Config**:
- Dataset: `xauusd_15m_1year2024.csv`
- Epochs: 30 (quick test)
- All current settings

**Metrics to Capture**:
- Epoch-by-epoch direction accuracy (train/val)
- Balanced accuracy, F1, MCC
- Predicted class ratio per epoch
- Entropy trend
- Confusion matrices
- Epoch when collapse occurs (if any)

**Success Criteria**:
- Document collapse behavior quantitatively
- Identify critical epochs
- Establish improvement baseline

---

## 5. ITERATIVE IMPROVEMENT PROTOCOL

### Iteration Loop
1. **Baseline**: Run current config, log all metrics
2. **Hypothesis**: Select 2-3 changes from recommendations
3. **Implement**: Make targeted changes
4. **Test**: Run 30-50 epochs
5. **Evaluate**: Compare metrics to baseline
6. **Decision**:
   - If improved: Keep changes, proceed to next iteration
   - If worse: Revert, try different changes
   - If collapsed: Apply mitigations, retry
7. **Repeat** until success criteria met

### Success Criteria (Must Meet ALL)
✅ **No Collapse**: Predicted class ratio stays 30-70% for last 5 epochs  
✅ **High Accuracy**: Validation direction accuracy > baseline + 5%  
✅ **Stable**: Direction accuracy stable (std < 2%) over last 5 epochs  
✅ **Entropy**: Validation entropy > 0.8 (for ternary) consistently  
✅ **Balanced**: Balanced accuracy > 0.60 and MCC > 0.30  

---

## 6. IMPLEMENTATION NOTES

### Code Changes Required
1. **`utils/model_utils.py`** - DirectionHead:
   - Add margin computation
   - Add label smoothing option
   - Tune dropout schedule

2. **`training/loss.py`** - EnhancedMultiTaskLoss:
   - Switch default to CB-Focal
   - Increase gamma
   - Enable distribution matching
   - Update temperature schedule

3. **`config_optimized.yaml`**:
   - Update loss settings
   - Adjust hyperparameters
   - Enable anti-collapse features

4. **`scripts/train.py`** - Trainer:
   - Save best by balanced_accuracy
   - Log confusion matrices
   - Implement checkpoint reversion

5. **`data/loaders.py`** (future):
   - Implement streaming for 20-year data

---

## 7. RISK ASSESSMENT

### Low Risk Changes
- Increase focal gamma
- Enable distribution matching
- Increase entropy regularization
- Add label smoothing
- Log more metrics

### Medium Risk Changes
- Increase learning rate
- Change scheduler
- Adjust temperature schedule
- Increase batch size (memory)

### High Risk Changes
- Switch to entirely different loss (LDAM)
- Major architecture changes
- Disable balanced sampling
- Very aggressive regularization

**Strategy**: Start with low-risk high-impact changes, then gradually add medium-risk improvements.

---

## 8. NEXT STEPS

1. ✅ **Baseline Run**: Execute 30-epoch run with current config
2. **Implement Phase 1**: Critical fixes (CB-Focal, gamma, distribution matching, entropy)
3. **Test Phase 1**: 50-epoch run, evaluate improvements
4. **Implement Phase 2**: Architecture improvements (margins, label smoothing, dropout)
5. **Test Phase 2**: 80-epoch run, monitor stability
6. **Scale to 10-year data**: Implement streaming loader
7. **Final validation**: 100-epoch run on 10-year data
8. **Scale to 20-year**: Deploy on full dataset

---

**End of Report**
