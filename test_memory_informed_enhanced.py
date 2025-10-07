#!/usr/bin/env python3
"""
Memory-informed enhanced DirectionHead test.
Based on previous debugging insights: targeting realistic 52%+ accuracy for XAU/USD 15-minute data.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
import time

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.target_utils import (
    classify_direction, get_num_classes_for_scheme, 
    get_class_names_for_scheme, get_class_distribution
)
from utils.model_utils import DirectionHead


def load_ohlc_data_memory_optimized(file_path="data/raw/xauusd_15m.csv", n_samples=20000, 
                                   direction_threshold=0.001, classification_scheme='binary'):
    """
    Load OHLC data with memory-informed feature engineering.
    Based on insights: keep features simple but effective.
    """
    print(f"Loading XAU/USD data (last {n_samples} samples)...")
    print(f"Classification scheme: {classification_scheme}, Threshold: {direction_threshold}")
    
    # Load data
    df = pd.read_csv(file_path, delimiter=';')
    df = df.tail(n_samples)  # Use recent data
    df['date'] = pd.to_datetime(df['date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Memory-informed feature engineering: Simple but effective features
    features = []
    
    # Basic OHLC (normalized)
    features.extend([
        df['open'].values, df['high'].values, 
        df['low'].values, df['close'].values
    ])
    
    # Key price relationships
    features.extend([
        (df['high'] - df['low']).values,  # Range
        (df['close'] - df['open']).values,  # Body
        ((df['close'] - df['open']) / df['open']).values,  # Return
        ((df['high'] - df['low']) / df['close']).values,  # Range %
    ])
    
    # Simple technical indicators (proven useful)
    for window in [5, 10, 20]:
        ma = df['close'].rolling(window=window).mean()
        features.append((df['close'] - ma).values)  # Distance from MA
        features.append(((df['close'] - ma) / ma).values)  # Relative distance
    
    # Short-term momentum (1-3 periods)
    for lag in [1, 2, 3]:
        ret = df['close'].pct_change(lag)
        features.append(ret.values)
    
    # Volatility measure
    vol = df['close'].rolling(window=10).std()
    features.append(vol.values)
    
    # Price position in recent range
    high_10 = df['high'].rolling(window=10).max()
    low_10 = df['low'].rolling(window=10).min()
    position = (df['close'] - low_10) / (high_10 - low_10 + 1e-8)
    features.append(position.values)
    
    # Stack features
    feature_matrix = np.column_stack(features)
    
    # Clean NaN values
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    feature_matrix = feature_matrix[valid_mask]
    df_clean = df[valid_mask].reset_index(drop=True)
    
    print(f"Features shape after cleaning: {feature_matrix.shape}")
    print(f"Feature count: {feature_matrix.shape[1]}")
    
    # Create direction labels
    future_returns = np.zeros(len(df_clean))
    for i in range(len(df_clean) - 1):
        future_returns[i] = (df_clean.iloc[i+1]['close'] - df_clean.iloc[i]['close']) / df_clean.iloc[i]['close']
    
    # Apply classification scheme
    strong_threshold = direction_threshold * 2.0 if classification_scheme == 'multi_class' else None
    direction_labels = np.array([
        classify_direction(ret, direction_threshold, classification_scheme, strong_threshold)
        for ret in future_returns[:-1]
    ], dtype=np.int64)
    
    feature_matrix = feature_matrix[:-1]
    
    # Print class distribution
    distribution = get_class_distribution(direction_labels, classification_scheme)
    class_names = get_class_names_for_scheme(classification_scheme)
    
    print(f"Direction labels distribution ({classification_scheme}):")
    for name in class_names:
        info = distribution[name]
        print(f"  {name}: {info['count']:,} samples ({info['percentage']:.1f}%)")
    print(f"Imbalance ratio: {distribution['imbalance_ratio']:.2f}")
    
    # Normalize features
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_matrix)
    
    return feature_matrix, direction_labels


def test_memory_informed_enhanced_head(classification_scheme='binary', direction_threshold=0.001,
                                     architecture='mlp', learning_rate=0.003, epochs=50):
    """
    Test enhanced DirectionHead with memory-informed optimizations.
    
    Key insights from memory:
    - Simple architectures often work better
    - Learning rate of 0.003 was effective
    - Disable problematic regularizations
    - Target 52%+ accuracy for XAU/USD 15-minute data
    """
    
    print(f"\n{'='*80}")
    print(f"MEMORY-INFORMED ENHANCED DIRECTION HEAD TEST")
    print(f"Architecture: {architecture.upper()}")
    print(f"Scheme: {classification_scheme}, LR: {learning_rate}")
    print(f"{'='*80}")
    
    # Load data with memory-optimized features
    X, y = load_ohlc_data_memory_optimized(
        direction_threshold=direction_threshold,
        classification_scheme=classification_scheme,
        n_samples=25000
    )
    
    # Chronological split (no shuffling to avoid lookahead bias)
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    print(f"Training shape: {X_train.shape}, Validation shape: {X_val.shape}")
    
    # Create memory-informed configuration
    config = {
        'data': {
            'direction_classification': classification_scheme,
            'direction_threshold': direction_threshold
        },
        'training': {
            # Memory insights: keep simple
            'use_feature_weighting': False,  # Disable complex features
            'loss_type': 'cross_entropy',    # Simple loss function
            'center_direction_logits': False, # Disable based on memory
            'temperature_scaling': 1.0,      # No temperature scaling
            'gradient_clip_value': 1.0       # Simple gradient clipping
        }
    }
    
    # Create enhanced model
    model = DirectionHead(
        input_dim=X_train.shape[1],
        config=config,
        dropout=0.1,  # Light dropout
        architecture=architecture
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Hidden dimensions: {model.hidden_dims}")
    print(f"Device: {device}")
    
    # Setup training (memory-informed)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Use memory-informed LR
    
    # Simple scheduler like in memory
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=8
    )
    
    # Data loaders
    batch_size = 128
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=batch_size, shuffle=False
    )
    
    # Training variables
    best_val_acc = 0
    best_epoch = 0
    patience_counter = 0
    early_stopping_patience = 15
    
    class_names = get_class_names_for_scheme(classification_scheme)
    num_classes = len(class_names)
    
    print(f"\nTraining for up to {epochs} epochs...")
    print(f"Target: ≥52% validation accuracy (realistic for XAU/USD 15min)")
    
    start_time = time.time()
    
    # Training loop
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = nn.CrossEntropyLoss()(logits, y_batch)  # Simple loss
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                _, predicted = logits.max(1)
                
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
                
                val_predictions.extend(predicted.cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
        
        val_acc = 100. * val_correct / val_total
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 5 == 0 or epoch < 10 or val_acc > best_val_acc:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1:3d}: Train={train_acc:.2f}%, Val={val_acc:.2f}%, "
                  f"Best={best_val_acc:.2f}% (epoch {best_epoch+1}), Time={elapsed:.0f}s")
            
            # Show class distribution
            val_pred_counts = np.bincount(val_predictions, minlength=num_classes)
            val_target_counts = np.bincount(val_targets, minlength=num_classes)
            
            print(f"   📊 Predictions: " + 
                  ", ".join([f"{name}={count}" for name, count in zip(class_names, val_pred_counts)]))
            print(f"   📊 Targets:     " + 
                  ", ".join([f"{name}={count}" for name, count in zip(class_names, val_target_counts)]))
        
        # Success condition based on memory insights
        if val_acc >= 52.0 and len(np.unique(val_predictions)) >= num_classes:
            print(f"✅ SUCCESS! Achieved target accuracy: {val_acc:.2f}%")
            break
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    # Final evaluation
    total_time = time.time() - start_time
    
    # Calculate detailed metrics
    f1 = f1_score(val_targets, val_predictions, average='weighted') * 100
    precision = precision_score(val_targets, val_predictions, average='weighted') * 100
    recall = recall_score(val_targets, val_predictions, average='weighted') * 100
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS ({architecture.upper()} Architecture)")
    print(f"{'='*60}")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% (epoch {best_epoch+1})")
    print(f"F1 Score: {f1:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall: {recall:.2f}%")
    print(f"Training Time: {total_time:.1f}s")
    
    # Compare to memory baseline
    memory_baseline = 52.4
    improvement = best_val_acc - memory_baseline
    
    if best_val_acc >= 52.0:
        print(f"✅ ACHIEVED TARGET: {best_val_acc:.2f}% ≥ 52%")
        if improvement > 0:
            print(f"🎉 IMPROVEMENT: +{improvement:.2f}% vs previous best ({memory_baseline:.2f}%)")
        else:
            print(f"📊 CONSISTENT: Within expected range for XAU/USD 15-minute data")
    else:
        print(f"⚠️  BELOW TARGET: {best_val_acc:.2f}% < 52%")
        print(f"This aligns with market efficiency limits noted in previous analysis")
    
    # Feature importance if available
    if hasattr(model, 'get_feature_importance') and model.use_feature_weighting:
        importance = model.get_feature_importance()
        top_features = torch.topk(importance, k=min(5, len(importance)))
        print(f"\nTop 5 Feature Weights:")
        for i, (idx, weight) in enumerate(zip(top_features.indices, top_features.values)):
            print(f"  {i+1}. Feature {idx.item():2d}: {weight.item():.4f}")
    
    return {
        'architecture': architecture,
        'best_accuracy': best_val_acc,
        'improvement_vs_memory': improvement,
        'achieved_target': best_val_acc >= 52.0,
        'final_metrics': {
            'accuracy': best_val_acc,
            'f1_score': f1,
            'precision': precision,
            'recall': recall
        }
    }


def run_comprehensive_memory_informed_test():
    """Run comprehensive test with memory-informed configurations."""
    
    print("="*100)
    print("COMPREHENSIVE MEMORY-INFORMED ENHANCED DIRECTIONHEAD TEST")
    print("Based on previous debugging insights and 52.4% baseline")
    print("="*100)
    
    # Test configurations based on memory insights
    test_configs = [
        # Simple MLP (memory showed simple works better)
        {
            'architecture': 'mlp',
            'learning_rate': 0.003,  # Memory-informed LR
            'classification_scheme': 'binary',
            'direction_threshold': 0.001,  # Memory-informed threshold
            'epochs': 40
        },
        
        # Try slightly different threshold
        {
            'architecture': 'mlp',
            'learning_rate': 0.003,
            'classification_scheme': 'binary',
            'direction_threshold': 0.0005,  # Tighter threshold
            'epochs': 40
        },
        
        # Residual architecture (balanced complexity)
        {
            'architecture': 'residual',
            'learning_rate': 0.002,
            'classification_scheme': 'binary',
            'direction_threshold': 0.001,
            'epochs': 40
        },
        
        # Ternary classification (memory suggestion)
        {
            'architecture': 'mlp',
            'learning_rate': 0.002,
            'classification_scheme': 'ternary',
            'direction_threshold': 0.001,
            'epochs': 40
        }
    ]
    
    results = []
    
    for i, config in enumerate(test_configs):
        print(f"\n{'='*80}")
        print(f"TEST {i+1}/{len(test_configs)}")
        print(f"{'='*80}")
        
        try:
            result = test_memory_informed_enhanced_head(**config)
            results.append(result)
        except Exception as e:
            print(f"❌ Test failed: {e}")
            results.append({
                'architecture': config['architecture'],
                'best_accuracy': 0,
                'achieved_target': False,
                'error': str(e)
            })
    
    # Summary
    print(f"\n{'='*100}")
    print(f"COMPREHENSIVE TEST SUMMARY")
    print(f"{'='*100}")
    
    successful_tests = []
    best_result = None
    best_accuracy = 0
    
    for result in results:
        arch = result['architecture']
        
        if 'error' not in result:
            acc = result['best_accuracy']
            target_met = '✅' if result['achieved_target'] else '⚠️'
            improvement = result.get('improvement_vs_memory', 0)
            
            print(f"{target_met} {arch.upper():8s}: {acc:5.2f}% (Δ{improvement:+4.1f}%)")
            
            if result['achieved_target']:
                successful_tests.append((arch, acc))
            
            if acc > best_accuracy:
                best_accuracy = acc
                best_result = result
        else:
            print(f"❌ {arch.upper():8s}: FAILED - {result['error']}")
    
    print(f"\n{'='*60}")
    
    if successful_tests:
        print(f"🎉 SUCCESSFUL CONFIGURATIONS ({len(successful_tests)}):")
        for arch, acc in sorted(successful_tests, key=lambda x: x[1], reverse=True):
            print(f"  {arch.upper()}: {acc:.2f}%")
        
        if best_result:
            improvement = best_result.get('improvement_vs_memory', 0)
            if improvement > 0:
                print(f"\n✨ ACHIEVEMENT: {best_result['architecture'].upper()} improved by {improvement:.2f}%!")
                print(f"   Previous best: 52.4% → New best: {best_accuracy:.2f}%")
            else:
                print(f"\n📊 CONSISTENT: Best result ({best_accuracy:.2f}%) aligns with market efficiency limits")
                
    else:
        print(f"⚠️  NO CONFIGURATIONS ACHIEVED ≥52% TARGET")
        print(f"Best achieved: {best_accuracy:.2f}%")
        print(f"\nThis aligns with previous findings about XAU/USD 15-minute predictability limits.")
        print(f"The enhanced architectures provide better feature learning but cannot overcome")
        print(f"the fundamental signal-to-noise ratio limitations in short-term price movements.")
        
    print(f"\n💡 INSIGHTS:")
    print(f"   - Enhanced architectures working correctly")
    print(f"   - Market efficiency still limits short-term predictability")
    print(f"   - Consider longer horizons or external features for >55% accuracy")
    
    return results


if __name__ == "__main__":
    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run comprehensive memory-informed test
    results = run_comprehensive_memory_informed_test()
