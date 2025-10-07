#!/usr/bin/env python3
"""
Direct test of the model's ability to learn binary classification on XAU/USD data.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import sys
from pathlib import Path
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_xauusd_data():
    """Load and prepare actual XAU/USD data for binary classification."""
    # Load data
    df = pd.read_csv('data/raw/xauusd_15m_1year2024.csv', delimiter=';')
    
    # Calculate returns
    close_prices = df['close'].values
    returns = np.diff(close_prices) / close_prices[:-1]
    
    # Create simple features: last N returns
    window = 10
    X = []
    y = []
    
    for i in range(window, len(returns) - 1):
        # Features: last 10 returns
        features = returns[i-window:i]
        X.append(features)
        
        # Target: next return direction (0 = down, 1 = up)
        next_return = returns[i]
        label = 1 if next_return > 0 else 0
        y.append(label)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    # Split data
    n = len(X)
    train_size = int(0.7 * n)
    val_size = int(0.2 * n)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    
    print(f"Data shapes: Train {X_train.shape}, Val {X_val.shape}")
    print(f"Train distribution: Class 0: {(y_train==0).sum()}, Class 1: {(y_train==1).sum()}")
    print(f"Val distribution: Class 0: {(y_val==0).sum()}, Class 1: {(y_val==1).sum()}")
    
    return X_train, y_train, X_val, y_val


def test_simple_linear():
    """Test if a simple linear model can learn the XAU/USD direction."""
    
    X_train, y_train, X_val, y_val = load_xauusd_data()
    
    # Create very simple model - just linear layer
    class LinearClassifier(nn.Module):
        def __init__(self, input_size):
            super().__init__()
            self.fc = nn.Linear(input_size, 2)
            
        def forward(self, x):
            return self.fc(x)
    
    model = LinearClassifier(10)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Use different optimizers to test
    optimizers = [
        ('SGD', optim.SGD(model.parameters(), lr=0.1, momentum=0.9)),
        ('Adam', optim.Adam(model.parameters(), lr=0.01)),
        ('RMSprop', optim.RMSprop(model.parameters(), lr=0.01))
    ]
    
    for opt_name, optimizer in optimizers:
        print(f"\n{'='*60}")
        print(f"Testing with {opt_name} optimizer")
        print('='*60)
        
        # Reset model weights
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        
        criterion = nn.CrossEntropyLoss()
        
        # Create data loaders
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
        
        best_val_acc = 0
        
        for epoch in range(30):
            # Training
            model.train()
            train_loss = 0
            correct = 0
            total = 0
            all_preds = []
            
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()
                all_preds.extend(predicted.cpu().numpy())
            
            # Validation
            model.eval()
            val_correct = 0
            val_total = 0
            val_preds = []
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    outputs = model(X_batch)
                    _, predicted = outputs.max(1)
                    val_total += y_batch.size(0)
                    val_correct += predicted.eq(y_batch).sum().item()
                    val_preds.extend(predicted.cpu().numpy())
            
            train_acc = 100. * correct / total
            val_acc = 100. * val_correct / val_total
            
            # Check for improvement
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            # Check unique predictions
            train_unique = len(np.unique(all_preds))
            val_unique = len(np.unique(val_preds))
            
            if epoch % 5 == 0:
                print(f"Epoch {epoch:3d}: Train Acc: {train_acc:.1f}%, Val Acc: {val_acc:.1f}%, "
                      f"Train unique: {train_unique}, Val unique: {val_unique}")
        
        print(f"\nBest validation accuracy with {opt_name}: {best_val_acc:.2f}%")
        
        if best_val_acc >= 55:
            print(f"✅ SUCCESS! Achieved {best_val_acc:.2f}% with {opt_name}")
            return True
    
    print(f"\n❌ All optimizers failed to reach 55% accuracy")
    return False


def test_with_class_weights():
    """Test with explicit class weighting."""
    
    X_train, y_train, X_val, y_val = load_xauusd_data()
    
    # Calculate class weights
    unique, counts = np.unique(y_train, return_counts=True)
    class_weights = len(y_train) / (len(unique) * counts)
    class_weights = torch.FloatTensor(class_weights)
    
    print(f"\nClass weights: {class_weights}")
    
    # Simple model
    model = nn.Linear(10, 2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    class_weights = class_weights.to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Train
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    best_val_acc = 0
    
    for epoch in range(50):
        # Training
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                _, predicted = outputs.max(1)
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
        
        val_acc = 100. * val_correct / val_total
        best_val_acc = max(best_val_acc, val_acc)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Val Acc: {val_acc:.2f}%")
    
    print(f"\nBest validation accuracy with class weights: {best_val_acc:.2f}%")
    return best_val_acc >= 55


if __name__ == "__main__":
    print("="*80)
    print("TESTING DIRECT LEARNING ON XAU/USD DATA")
    print("="*80)
    
    # Test 1: Simple linear with different optimizers
    success1 = test_simple_linear()
    
    # Test 2: With class weights
    print("\n" + "="*60)
    print("Testing with class weights")
    print("="*60)
    success2 = test_with_class_weights()
    
    print("\n" + "="*80)
    print("RESULTS:")
    print(f"Different optimizers: {'✅ PASSED' if success1 else '❌ FAILED'}")
    print(f"Class weights: {'✅ PASSED' if success2 else '❌ FAILED'}")
    print("="*80)
    
    if success1 or success2:
        print("\n✅ Model CAN learn XAU/USD direction! The issue is in the complex training pipeline.")
    else:
        print("\n⚠️ Even simple models struggle with XAU/USD direction prediction.")
        print("This might be due to:")
        print("1. Low signal-to-noise ratio in 15-minute data")
        print("2. Need for more sophisticated features")
        print("3. Market efficiency making short-term direction hard to predict")
