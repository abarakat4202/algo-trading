#!/usr/bin/env python3
"""
Focused test for enhanced DirectionHead based on previous findings.
Tests specific improvements while respecting the ~52% accuracy limit for XAU/USD 15-minute data.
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


def load_xauusd_data(n_samples=30000, direction_threshold=0.001):
    """Load XAU/USD data with enhanced features."""
    print(f"Loading XAU/USD data (last {n_samples} samples)...")
    
    df = pd.read_csv("data/raw/xauusd_15m.csv", delimiter=';')
    df = df.tail(n_samples)
    df['date'] = pd.to_datetime(df['date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Enhanced feature engineering
    features = []
    
    # Basic OHLC
    features.extend([df['open'], df['high'], df['low'], df['close']])
    
    # Price relationships
    features.extend([
        df['high'] - df['low'],  # Range
        df['close'] - df['open'],  # Body
        (df['high'] - df['low']) / df['close'],  # Range %
        (df['close'] - df['open']) / df['open'],  # Return
    ])
    
    # Technical indicators (multiple timeframes)
    for window in [5, 10, 20]:
        ma = df['close'].rolling(window=window).mean()
        features.append(df['close'] - ma)  # Distance from MA
        features.append((df['close'] - ma) / ma)  # Relative distance
        
        # Volatility
        vol = df['close'].rolling(window=window).std()
        features.append(vol)
        
        # Price position in range
        high_max = df['high'].rolling(window=window).max()
        low_min = df['low'].rolling(window=window).min()
        position = (df['close'] - low_min) / (high_max - low_min + 1e-8)
        features.append(position)
    
    # Lagged returns
    for lag in [1, 2, 3]:
        features.append(df['close'].pct_change(lag))
    
    # Time features (cyclical)
    df['hour'] = df['date'].dt.hour
    features.extend([
        np.sin(2 * np.pi * df['hour'] / 24),
        np.cos(2 * np.pi * df['hour'] / 24)
    ])
    
    # Stack and clean
    feature_matrix = np.column_stack(features)
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    feature_matrix = feature_matrix[valid_mask]
    df_clean = df[valid_mask].reset_index(drop=True)
    
    # Create direction labels (binary)
    future_returns = np.zeros(len(df_clean))
    for i in range(len(df_clean) - 1):
        future_returns[i] = (df_clean.iloc[i+1]['close'] - df_clean.iloc[i]['close']) / df_clean.iloc[i]['close']
    
    direction_labels = np.array([
        classify_direction(ret, direction_threshold, 'binary', None)
        for ret in future_returns[:-1]  # Remove last element
    ], dtype=np.int64)
    
    feature_matrix = feature_matrix[:-1]  # Remove last row
    
    print(f"Final shape: {feature_matrix.shape}, Labels: {direction_labels.shape}")
    
    # Class distribution
    unique, counts = np.unique(direction_labels, return_counts=True)
    for i, (cls, count) in enumerate(zip(unique, counts)):
        pct = count / len(direction_labels) * 100
        label = "DOWN" if cls == 0 else "UP"
        print(f"  {label}: {count:,} samples ({pct:.1f}%)")
    
    # Normalize features
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_matrix)
    
    return feature_matrix, direction_labels


def test_architecture(architecture='hybrid', learning_rate=0.002, dropout=0.1, 
                     use_focal_loss=False, epochs=30):
    """Test specific architecture configuration."""
    
    print(f"\n{'='*60}")
    print(f"Testing {architecture.upper()} Architecture")
    print(f"LR: {learning_rate}, Dropout: {dropout}, Focal: {use_focal_loss}")
    print(f"{'='*60}")
    
    # Load data
    X, y = load_xauusd_data(direction_threshold=0.0005)  # Tighter threshold
    
    # Split data chronologically (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")
    
    # Create configuration
    config = {
        'data': {'direction_classification': 'binary', 'direction_threshold': 0.0005},
        'training': {
            'use_feature_weighting': True,
            'loss_type': 'focal' if use_focal_loss else 'cross_entropy',
            'focal_alpha': 1.0,
            'focal_gamma': 2.0,
            'center_direction_logits': False,  # Disable based on memory
            'temperature_scaling': 1.0
        }
    }
    
    # Create model
    model = DirectionHead(
        input_dim=X_train.shape[1],
        config=config,
        dropout=dropout,
        architecture=architecture
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=5)
    
    # Data loaders
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=128, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=128, shuffle=False
    )
    
    best_val_acc = 0
    best_metrics = {}
    
    # Training loop
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            
            if use_focal_loss:
                loss = model.compute_loss(logits, y_batch)
            else:
                loss = nn.CrossEntropyLoss()(logits, y_batch)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                _, predicted = logits.max(1)
                
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
        
        val_acc = 100. * val_correct / val_total
        
        # Calculate detailed metrics
        f1 = f1_score(all_targets, all_preds, average='weighted') * 100
        precision = precision_score(all_targets, all_preds, average='weighted') * 100
        recall = recall_score(all_targets, all_preds, average='weighted') * 100
        
        scheduler.step(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_metrics = {
                'accuracy': val_acc,
                'f1_score': f1,
                'precision': precision,
                'recall': recall,
                'predictions': all_preds,
                'targets': all_targets
            }
        
        if epoch % 5 == 0 or epoch < 10:
            print(f"Epoch {epoch+1:2d}: Train={train_acc:.2f}%, Val={val_acc:.2f}%, "
                  f"F1={f1:.2f}%, Best={best_val_acc:.2f}%")
    
    print(f"\nFINAL RESULTS:")
    print(f"Best Accuracy: {best_val_acc:.2f}%")
    print(f"F1 Score: {best_metrics['f1_score']:.2f}%")
    print(f"Precision: {best_metrics['precision']:.2f}%")
    print(f"Recall: {best_metrics['recall']:.2f}%")
    
    # Class distribution
    pred_counts = np.bincount(best_metrics['predictions'])
    target_counts = np.bincount(best_metrics['targets'])
    print(f"Predictions: DOWN={pred_counts[0]}, UP={pred_counts[1]}")
    print(f"Targets:     DOWN={target_counts[0]}, UP={target_counts[1]}")
    
    # Feature importance if available
    if hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
        top_5_idx = torch.topk(importance, k=5).indices
        print(f"Top 5 features: {top_5_idx.tolist()}")
    
    success = best_val_acc >= 52.0  # Realistic target based on memory
    print(f"{'✅ SUCCESS' if success else '⚠️  BELOW TARGET'}: {best_val_acc:.2f}% ({'≥52%' if success else '<52%'})")
    
    return best_val_acc, best_metrics


def main():
    """Run focused tests on enhanced architectures."""
    
    print("="*80)
    print("FOCUSED ENHANCED DIRECTION HEAD TESTING")
    print("Based on previous findings: targeting realistic 52%+ accuracy")
    print("="*80)
    
    # Test configurations based on memory insights
    test_configs = [
        # Simple approaches first (memory showed simpler is better)
        {'architecture': 'mlp', 'learning_rate': 0.003, 'dropout': 0.1, 'use_focal_loss': False},
        {'architecture': 'mlp', 'learning_rate': 0.002, 'dropout': 0.2, 'use_focal_loss': True},
        
        # Residual architecture
        {'architecture': 'residual', 'learning_rate': 0.002, 'dropout': 0.15, 'use_focal_loss': False},
        
        # Hybrid architecture (most complex)
        {'architecture': 'hybrid', 'learning_rate': 0.001, 'dropout': 0.2, 'use_focal_loss': False},
    ]
    
    results = []
    
    for i, config in enumerate(test_configs):
        print(f"\n{'='*20} TEST {i+1}/{len(test_configs)} {'='*20}")
        
        try:
            acc, metrics = test_architecture(**config)
            results.append({
                'config': config,
                'accuracy': acc,
                'success': acc >= 52.0
            })
        except Exception as e:
            print(f"❌ Test failed: {e}")
            results.append({
                'config': config,
                'accuracy': 0,
                'success': False,
                'error': str(e)
            })
    
    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY OF RESULTS")
    print(f"{'='*80}")
    
    successful_tests = []
    for i, result in enumerate(results):
        config = result['config']
        arch = config['architecture']
        lr = config['learning_rate']
        focal = 'Focal' if config['use_focal_loss'] else 'CE'
        
        if 'error' not in result:
            acc = result['accuracy']
            status = '✅' if result['success'] else '⚠️'
            print(f"{status} {arch:8s} | LR:{lr:.3f} | {focal:5s} | {acc:5.2f}%")
            
            if result['success']:
                successful_tests.append((arch, acc))
        else:
            print(f"❌ {arch:8s} | LR:{lr:.3f} | {focal:5s} | ERROR")
    
    print(f"\n{'='*50}")
    if successful_tests:
        print(f"🎉 SUCCESSFUL CONFIGURATIONS ({len(successful_tests)}):")
        for arch, acc in sorted(successful_tests, key=lambda x: x[1], reverse=True):
            print(f"  {arch}: {acc:.2f}%")
        
        best_arch, best_acc = successful_tests[0]
        print(f"\n🏆 BEST: {best_arch} with {best_acc:.2f}% accuracy")
        
        if best_acc > 52.5:
            print(f"✨ Exceeded baseline! This is a meaningful improvement.")
        else:
            print(f"📊 Within expected range based on XAU/USD 15min characteristics.")
            
    else:
        print(f"⚠️  No configurations achieved ≥52% accuracy.")
        print(f"This aligns with previous findings about market efficiency limits.")
        print(f"\nRECOMMENDATIONS:")
        print(f"- Try longer prediction horizons (1-4 hours)")
        print(f"- Add external features (economic indicators, sentiment)")
        print(f"- Use ensemble methods")
        print(f"- Focus on risk management with current 52% baseline")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
