#!/usr/bin/env python3
"""
Quick test to verify enhanced DirectionHead works correctly.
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

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.target_utils import classify_direction, get_num_classes_for_scheme, get_class_names_for_scheme
from utils.model_utils import DirectionHead


def load_simple_data():
    """Load simple XAU/USD data."""
    df = pd.read_csv("data/raw/xauusd_15m.csv", delimiter=';').tail(10000)
    df['date'] = pd.to_datetime(df['date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Simple features
    features = [
        df['open'].values, df['high'].values, df['low'].values, df['close'].values,
        (df['high'] - df['low']).values,  # Range
        (df['close'] - df['open']).values,  # Body
        (df['close'] - df['open']) / df['open'],  # Return
    ]
    
    # Add simple MA
    ma5 = df['close'].rolling(5).mean()
    features.append((df['close'] - ma5).values)
    
    feature_matrix = np.column_stack(features)
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    feature_matrix = feature_matrix[valid_mask]
    df_clean = df[valid_mask].reset_index(drop=True)
    
    # Direction labels
    future_returns = np.zeros(len(df_clean))
    for i in range(len(df_clean) - 1):
        future_returns[i] = (df_clean.iloc[i+1]['close'] - df_clean.iloc[i]['close']) / df_clean.iloc[i]['close']
    
    direction_labels = np.array([
        classify_direction(ret, 0.0005, 'binary', None)
        for ret in future_returns[:-1]
    ], dtype=np.int64)
    
    feature_matrix = feature_matrix[:-1]
    
    # Normalize
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_matrix)
    
    print(f"Data shape: {feature_matrix.shape}, Labels: {direction_labels.shape}")
    unique, counts = np.unique(direction_labels, return_counts=True)
    print(f"Class distribution: DOWN={counts[0]}, UP={counts[1]}")
    
    return feature_matrix, direction_labels


def test_enhanced_head(architecture='mlp'):
    """Test specific enhanced architecture."""
    print(f"\nTesting {architecture.upper()} DirectionHead...")
    
    X, y = load_simple_data()
    
    # Split
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    # Config
    config = {
        'data': {'direction_classification': 'binary'},
        'training': {
            'use_feature_weighting': False,  # Simplify
            'center_direction_logits': False,
            'loss_type': 'cross_entropy'
        }
    }
    
    # Model
    model = DirectionHead(
        input_dim=X_train.shape[1],
        config=config,
        dropout=0.1,
        architecture=architecture
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Hidden dimensions: {model.hidden_dims}")
    
    # Test forward pass
    test_input = torch.randn(10, X_train.shape[1]).to(device)
    with torch.no_grad():
        output = model(test_input)
        print(f"Forward pass test: input {test_input.shape} -> output {output.shape}")
        print(f"Output logits range: [{output.min().item():.3f}, {output.max().item():.3f}]")
    
    # Quick training test
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=64, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=64, shuffle=False
    )
    
    print("\nQuick training test (5 epochs)...")
    
    for epoch in range(5):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                _, predicted = logits.max(1)
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%")
    
    success = val_acc >= 50.0  # Basic functionality test
    print(f"{'✅ PASS' if success else '❌ FAIL'}: Final validation accuracy = {val_acc:.2f}%")
    
    return success, val_acc


def main():
    """Test all architectures."""
    print("="*60)
    print("QUICK ENHANCED DIRECTIONHEAD TEST")
    print("="*60)
    
    architectures = ['mlp', 'residual', 'hybrid']
    results = {}
    
    for arch in architectures:
        try:
            success, acc = test_enhanced_head(arch)
            results[arch] = {'success': success, 'accuracy': acc}
        except Exception as e:
            print(f"❌ {arch.upper()} failed: {e}")
            results[arch] = {'success': False, 'error': str(e)}
    
    print(f"\n{'='*60}")
    print("SUMMARY:")
    print(f"{'='*60}")
    
    for arch, result in results.items():
        if 'error' not in result:
            status = '✅' if result['success'] else '⚠️'
            print(f"{status} {arch.upper():8s}: {result['accuracy']:.2f}%")
        else:
            print(f"❌ {arch.upper():8s}: ERROR - {result['error']}")
    
    working_archs = [arch for arch, result in results.items() if result.get('success', False)]
    
    if working_archs:
        print(f"\n🎉 Working architectures: {', '.join(working_archs)}")
        best_arch = max(working_archs, key=lambda x: results[x]['accuracy'])
        print(f"🏆 Best: {best_arch.upper()} with {results[best_arch]['accuracy']:.2f}%")
    else:
        print(f"\n⚠️  All architectures failed. Need to debug further.")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
