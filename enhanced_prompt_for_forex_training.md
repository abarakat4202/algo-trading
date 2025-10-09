# Enhanced AI Agent Prompt for Forex Direction Accuracy Optimization

## Primary Objective
Deep dive into the training workflow starting from `scripts/train.py` to identify, analyze, and optimize all elements affecting direction accuracy in forex time-series forecasting, ensuring the model achieves maximum directional prediction accuracy while avoiding class collapse into a single dominant prediction class.

## Task 1: Comprehensive Training Workflow Analysis

### 1.1 Core Elements Affecting Direction Accuracy

**Data Pipeline Components:**
- **Feature Engineering** (`data/features.py`, `data/preprocessors.py`):
  - Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic)
  - Microstructure features (lookback volatility, momentum)
  - Multi-timeframe features (if enabled)
  - Statistical features (quantiles, skewness, kurtosis)
  - Market regime features (volatility regimes, trend detection)
  - Feature selection methods (mutual_info, correlation, variance threshold)

- **Target Creation** (`data/targets.py`):
  - Direction classification schemes: binary (2), ternary (3), multi_class (4)
  - Threshold configuration: strong_direction_threshold, weak_direction_threshold
  - Forward-looking volatility calculation
  - Class distribution and imbalance handling

**Training Components:**
- **Loss Functions** (`training/loss.py`):
  - BalancedCrossEntropyLoss (automatic class balancing)
  - FocalLoss (handles moderate imbalance)
  - AsymmetricLoss (severe imbalance, focuses on hard negatives)
  - ClassBalancedFocalLoss (effective number of samples reweighting)
  - LDAMLoss (margin-based separation for minorities)
  - BalancedSoftmaxCE (principled logit adjustment)
  - Anti-collapse mechanisms: entropy regularization, distribution matching, temperature scaling

- **Sampling Strategies** (`utils/sampling_utils.py`):
  - BalancedRandomSampler (equal class sampling)
  - WeightedRandomSampler (smooth class balancing)
  - StratifiedBatchSampler (per-batch balance)
  - Time-series aware sampling (preserves temporal order)

- **Training Techniques** (`training/training.py`):
  - Curriculum learning (progressive difficulty)
  - Multi-stage training (direction → direction+OHLC → all tasks)
  - Data augmentation (MixUp, CutMix, time-series specific)
  - Gradient accumulation with adaptive scaling
  - Stochastic Weight Averaging (SWA)
  - Mixed precision training (AMP)
  - Flash Attention optimization

- **Model Architectures** (`models/`):
  - Temporal Fusion Transformer (attention-based, quantile regression)
  - Multiscale Transformer (multi-scale temporal patterns)
  - Hierarchical LSTM (multi-resolution temporal modeling)
  - Chronos (pre-trained foundation model)

### 1.2 Critical Factors for Direction Accuracy

**Class Imbalance Handling:**
- Dynamic class weight updates (per-batch or per-dataset)
- Multiple loss function options for different imbalance severities
- Entropy regularization to prevent single-class collapse
- Distribution matching to maintain prediction diversity
- Temperature scaling for logit calibration

**Temporal Dependencies:**
- Sequence length configuration (affects context window)
- Multi-scale temporal modeling (different time resolutions)
- Attention mechanisms for long-range dependencies
- Skip connections for gradient flow

**Feature Quality:**
- Feature selection to reduce noise
- Normalization strategies (StandardScaler, RobustScaler)
- Market regime awareness (different patterns in different regimes)
- Multi-timeframe feature aggregation

## Task 2: Optimization Strategies for Forex Markets

### 2.1 Forex-Specific Considerations

**Market Characteristics:**
- High liquidity with rapid price movements
- 24/5 trading (session overlaps affect volatility)
- Currency pair correlations
- Economic event impacts
- Technical analysis prevalence

**Recommended Optimizations:**
1. **Enhanced Feature Engineering:**
   - Currency strength indices
   - Cross-pair correlations
   - Session-specific features (Asian, European, US)
   - Economic calendar integration
   - Order flow imbalance proxies

2. **Advanced Target Engineering:**
   - Dynamic threshold adjustment based on volatility regime
   - Multi-horizon targets for different trading styles
   - Risk-adjusted direction labels

3. **Model Architecture Enhancements:**
   - Attention mechanisms for event detection
   - Multi-task learning (direction + volatility + regime)
   - Ensemble methods with diverse architectures

### 2.2 Component Compatibility Analysis

**Works Well Together:**
- TFT + Quantile loss + Balanced sampling
- LSTM + Multi-stage training + Curriculum learning
- Focal/Asymmetric loss + Entropy regularization + Temperature scaling
- Multi-timeframe features + Multiscale transformer
- SWA + Cosine annealing scheduler

**Potential Conflicts:**
- Aggressive balancing + Time series order (use StratifiedBatchSampler)
- Multiple augmentation techniques (use one at a time)
- High learning rates + Deep models (use warmup)
- Extreme class weights + Label smoothing (reduces effectiveness)

## Task 3: Optimized Configuration Generation

### 3.1 Key Optimization Targets for 20 Years of 15min Data

**Data Considerations:**
- ~1.75M samples (20 years × 250 trading days × 96 periods/day)
- Long-term pattern evolution
- Multiple market regimes
- Computational efficiency crucial

**Configuration Strategy:**
1. **Direction Classification:**
   - Use 'ternary' or 'multi_class' (avoid binary for nuanced movements)
   - Dynamic thresholds based on rolling volatility
   - Balanced loss functions with anti-collapse mechanisms

2. **Feature Engineering:**
   - Enable all microstructure and statistical features
   - Use longer lookback periods (50, 100, 200)
   - Keep feature selection disabled (let model learn importance)

3. **Model Selection:**
   - Primary: Temporal Fusion Transformer (best for long sequences)
   - Secondary: Multiscale Transformer (captures multiple timescales)
   - Avoid: Heavy ensemble (computational cost)

4. **Training Strategy:**
   - Multi-stage training with direction focus
   - BalancedSoftmaxCE or AsymmetricLoss for direction
   - Aggressive anti-collapse: high entropy weight, distribution matching
   - Longer training with patience

### 3.2 Create Optimized Configuration File

Generate `config_optimized.yaml` with:
- Optimized thresholds for 15min forex data
- Best loss function combinations
- Appropriate model hyperparameters
- Anti-collapse mechanisms maximized
- Computational efficiency considered
- Focus on direction accuracy metrics

## Task 4: Implementation Checklist

1. **Analyze current class distribution** in the 20-year dataset
2. **Test threshold sensitivity** for direction classification
3. **Implement dynamic threshold adjustment** based on market volatility
4. **Configure multi-stage training** with direction-focused early stages
5. **Enable all anti-collapse mechanisms** (entropy, distribution matching, temperature)
6. **Set up comprehensive monitoring** for class predictions per epoch
7. **Use stratified batch sampling** to ensure balanced batches
8. **Configure appropriate loss functions** based on actual imbalance ratio
9. **Optimize feature engineering** for forex-specific patterns
10. **Set up evaluation metrics** focused on balanced accuracy and per-class F1

## Expected Outcomes

- Direction accuracy > 60% (balanced across all classes)
- No class collapse (entropy > 1.0 for multi-class)
- Stable training without oscillations
- Good generalization across different market regimes
- Efficient training on GPU with 20 years of data

## Monitoring and Validation

Track these metrics throughout training:
- Per-class precision, recall, F1
- Prediction entropy (should stay high)
- Class distribution in predictions
- Matthews Correlation Coefficient
- Confusion matrix evolution
- Loss component contributions
- Gradient norms and parameter updates

This comprehensive analysis should guide the creation of an optimized configuration that maximizes direction accuracy while maintaining prediction diversity across all market conditions in the forex dataset.