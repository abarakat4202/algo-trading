#!/usr/bin/env python3
"""
Test if the model can learn binary direction classification using real OHLC data.
This helps isolate whether the issue is with the model architecture or training setup.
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

# Import target utilities
from utils.target_utils import (
    classify_direction, get_num_classes_for_scheme, 
    get_class_names_for_scheme, get_class_distribution
)


def load_ohlc_data(file_path, seq_len=32, direction_threshold=0.001, 
                   classification_scheme='binary', strong_threshold=None):
    """Load OHLC data and create sequences for direction classification."""
    print(f"Loading data from {file_path}...")
    print(f"Classification scheme: {classification_scheme}")
    
    # Load CSV with semicolon delimiter
    df = pd.read_csv(file_path, delimiter=';')
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Create basic features from OHLC
    features = []
    
    # Price features
    features.append(df['open'].values)
    features.append(df['high'].values)
    features.append(df['low'].values)
    features.append(df['close'].values)
    
    # Price relationships
    features.append((df['high'] - df['low']).values)  # Range
    features.append((df['close'] - df['open']).values)  # Body
    features.append(((df['high'] - df['low']) / df['close']).values)  # Range %
    features.append(((df['close'] - df['open']) / df['open']).values)  # Return
    
    # Moving averages
    for window in [5, 10, 20]:
        ma = df['close'].rolling(window=window).mean()
        features.append((df['close'] - ma).values)  # Distance from MA
    
    # Volume if available
    if 'volume' in df.columns:
        features.append(df['volume'].values)
    
    # Stack features
    feature_matrix = np.column_stack(features)
    
    # Remove NaN rows (from rolling calculations)
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    feature_matrix = feature_matrix[valid_mask]
    df_clean = df[valid_mask].reset_index(drop=True)
    
    print(f"Features shape after cleaning: {feature_matrix.shape}")
    
    # Create direction labels using configurable classification
    future_returns = np.zeros(len(df_clean))
    for i in range(len(df_clean) - 1):
        future_returns[i] = (df_clean.iloc[i+1]['close'] - df_clean.iloc[i]['close']) / df_clean.iloc[i]['close']
    
    # Apply classification scheme
    direction_labels = np.array([
        classify_direction(ret, direction_threshold, classification_scheme, strong_threshold)
        for ret in future_returns
    ], dtype=np.int64)
    
    # Remove last row (no future return)
    feature_matrix = feature_matrix[:-1]
    direction_labels = direction_labels[:-1]
    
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
    
    # Create sequences
    sequences = []
    labels = []
    
    for i in range(seq_len, len(feature_matrix)):
        sequences.append(feature_matrix[i-seq_len:i])
        labels.append(direction_labels[i])
    
    sequences = np.array(sequences, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    print(f"Final sequences shape: {sequences.shape}")
    print(f"Final labels shape: {labels.shape}")
    
    return sequences, labels


def create_train_val_split(X, y, train_ratio=0.8):
    """Split data chronologically (no shuffling to avoid look-ahead bias)."""
    split_idx = int(len(X) * train_ratio)
    
    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_val = X[split_idx:]
    y_val = y[split_idx:]
    
    return X_train, y_train, X_val, y_val


def test_simple_model(classification_scheme='binary', direction_threshold=0.001):
    """Test a simple LSTM model on configurable classification with real OHLC data."""
    
    print(f"\n=== Testing Simple LSTM Model ({classification_scheme}) ===")
    
    # Load real OHLC data
    data_path = "data/raw/xauusd_15m.csv"
    seq_len = 32
    strong_threshold = direction_threshold * 2.0 if classification_scheme == 'multi_class' else None
    
    X, y = load_ohlc_data(data_path, seq_len=seq_len, 
                          direction_threshold=direction_threshold,
                          classification_scheme=classification_scheme,
                          strong_threshold=strong_threshold)
    
    # Split data chronologically
    X_train, y_train, X_val, y_val = create_train_val_split(X, y, train_ratio=0.8)
    
    print(f"Training data shape: {X_train.shape}")
    
    # Get number of classes and class names
    num_classes = get_num_classes_for_scheme(classification_scheme)
    class_names = get_class_names_for_scheme(classification_scheme)
    
    # Print split distributions
    train_dist = get_class_distribution(y_train, classification_scheme)
    val_dist = get_class_distribution(y_val, classification_scheme)
    
    print("Training set distribution:")
    for name in class_names:
        print(f"  {name}: {train_dist[name]['count']:,} ({train_dist[name]['percentage']:.1f}%)")
    
    print("Validation set distribution:")
    for name in class_names:
        print(f"  {name}: {val_dist[name]['count']:,} ({val_dist[name]['percentage']:.1f}%)")
    
    # Create simple model
    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_classes):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, num_classes)
            
        def forward(self, x):
            _, (h_n, _) = self.lstm(x)
            out = self.fc(h_n.squeeze(0))
            return out
    
    n_features = X_train.shape[2]
    model = SimpleLSTM(n_features, 64, num_classes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.000001)
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Training loop
    print(f"\nTraining simple model with {num_classes} classes...")
    for epoch in range(10):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        train_predictions = []
        train_targets = []
        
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
            
            train_predictions.extend(predicted.cpu().numpy())
            train_targets.extend(y_batch.cpu().numpy())
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                _, predicted = outputs.max(1)
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
                val_predictions.extend(predicted.cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
        
        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total
        
        # Print epoch results with class distributions
        print(f"Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        # Print class distributions for this epoch
        train_pred_counts = np.bincount(train_predictions, minlength=num_classes)
        val_pred_counts = np.bincount(val_predictions, minlength=num_classes)
        val_target_counts = np.bincount(val_targets, minlength=num_classes)
        
        print(f"   📊 Val Predictions:   " + 
              ", ".join([f"{name}={count}" for name, count in zip(class_names, val_pred_counts)]))
        print(f"   📊 Val Targets:       " + 
              ", ".join([f"{name}={count}" for name, count in zip(class_names, val_target_counts)]))
        
        # Check for class collapse
        unique_preds = np.unique(val_predictions)
        if len(unique_preds) < num_classes:
            print(f"   ⚠️  Class collapse detected! Only predicting: {unique_preds}")
        
        if val_acc >= 52 and len(unique_preds) >= num_classes:  # Realistic threshold for real market data
            print(f"✅ SUCCESS! Model achieved reasonable accuracy. Val accuracy: {val_acc:.2f}%")
            return True
    
    print(f"❌ Model failed to achieve reasonable accuracy. Final val accuracy: {val_acc:.2f}%")
    return False


def test_our_direction_head(classification_scheme='binary', direction_threshold=0.001):
    """Test our actual DirectionHead implementation with real OHLC data."""
    from utils.model_utils import DirectionHead
    import yaml
    
    print(f"\n=== Testing DirectionHead ({classification_scheme}) ===")
    
    # Load config and override classification scheme
    with open('config_1years_gpu_simple.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with our classification scheme
    config['data']['direction_classification'] = classification_scheme
    config['data']['direction_threshold'] = direction_threshold
    
    # Load real OHLC data
    data_path = "data/raw/xauusd_15m_5years.csv"
    seq_len = 32
    strong_threshold = direction_threshold * 2.0 if classification_scheme == 'multi_class' else None
    
    X, y = load_ohlc_data(data_path, seq_len=seq_len, 
                          direction_threshold=direction_threshold,
                          classification_scheme=classification_scheme,
                          strong_threshold=strong_threshold)
    
    # Split data chronologically
    X_train, y_train, X_val, y_val = create_train_val_split(X, y, train_ratio=0.8)
    
    # Process features (use last timestep for classification)
    X_train_last = X_train[:, -1, :]  # (batch, features)
    X_val_last = X_val[:, -1, :]
    
    print(f"Training data shape: {X_train_last.shape}")
    print(f"Classification scheme: {config['data']['direction_classification']}")
    
    # Get number of classes and class names
    num_classes = get_num_classes_for_scheme(classification_scheme)
    class_names = get_class_names_for_scheme(classification_scheme)
    
    # Print split distributions
    train_dist = get_class_distribution(y_train, classification_scheme)
    val_dist = get_class_distribution(y_val, classification_scheme)
    
    print("Training set distribution:")
    for name in class_names:
        print(f"  {name}: {train_dist[name]['count']:,} ({train_dist[name]['percentage']:.1f}%)")
    
    print("Validation set distribution:")
    for name in class_names:
        print(f"  {name}: {val_dist[name]['count']:,} ({val_dist[name]['percentage']:.1f}%)")
    
    # Create model
    n_features = X_train_last.shape[1]
    head = DirectionHead(input_dim=n_features, config=config, dropout=0.1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head = head.to(device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(head.parameters(), lr=0.01)
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train_last), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val_last), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Training loop
    print(f"Training DirectionHead with {num_classes} classes...")
    for epoch in range(10):
        head.train()
        train_loss = 0
        correct = 0
        total = 0
        train_predictions = []
        train_targets = []
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = head(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += y_batch.size(0)
            correct += predicted.eq(y_batch).sum().item()
            
            train_predictions.extend(predicted.cpu().numpy())
            train_targets.extend(y_batch.cpu().numpy())
        
        # Validation
        head.eval()
        val_correct = 0
        val_total = 0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = head(X_batch)
                _, predicted = outputs.max(1)
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
                val_predictions.extend(predicted.cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
        
        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total
        
        # Print epoch results with class distributions
        print(f"Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        # Print class distributions for this epoch
        train_pred_counts = np.bincount(train_predictions, minlength=num_classes)
        val_pred_counts = np.bincount(val_predictions, minlength=num_classes)
        val_target_counts = np.bincount(val_targets, minlength=num_classes)
        
        print(f"   📊 Val Predictions:   " + 
              ", ".join([f"{name}={count}" for name, count in zip(class_names, val_pred_counts)]))
        print(f"   📊 Val Targets:       " + 
              ", ".join([f"{name}={count}" for name, count in zip(class_names, val_target_counts)]))
        
        # Check for class collapse
        unique_preds = np.unique(val_predictions)
        if len(unique_preds) < num_classes:
            print(f"   ⚠️  Class collapse detected! Only predicting: {unique_preds}")
        
        if val_acc >= 52 and len(unique_preds) >= num_classes:  # Realistic threshold for real market data
            print(f"✅ SUCCESS! DirectionHead achieved reasonable accuracy. Val accuracy: {val_acc:.2f}%")
            return True
    
    print(f"❌ DirectionHead failed to achieve reasonable accuracy. Final val accuracy: {val_acc:.2f}%")
    return False


if __name__ == "__main__":
    print("="*80)
    print("TESTING MODEL LEARNING CAPABILITY WITH CONFIGURABLE CLASSIFICATION")
    print("="*80)
    
    # Test different classification schemes
    # schemes_to_test = ['binary', 'ternary', 'multi_class']
    schemes_to_test = ['multi_class']
    direction_threshold = 0.0005
    
    results = {}
    
    for scheme in schemes_to_test:
        print(f"\n{'='*60}")
        print(f"TESTING CLASSIFICATION SCHEME: {scheme.upper()}")
        print(f"{'='*60}")
        
        
        # Test 1: Our DirectionHead
        print(f"\n--- Testing DirectionHead with {scheme} classification ---")
        success1 = test_our_direction_head(
            classification_scheme=scheme, 
            direction_threshold=direction_threshold
        )

        # Test 2: Simple LSTM
        print(f"\n--- Testing Simple LSTM with {scheme} classification ---")
        success2 = test_simple_model(
            classification_scheme=scheme, 
            direction_threshold=direction_threshold
        )
        
        results[scheme] = {
            'direction_head': success1,
            'simple_lstm': success2,
        }
    
    # Print final results summary
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY:")
    print("="*80)
    
    for scheme in schemes_to_test:
        print(f"\n{scheme.upper()} Classification:")
        print(f"  Simple LSTM:    {'✅ PASSED' if results[scheme]['simple_lstm'] else '❌ FAILED'}")
        print(f"  DirectionHead:  {'✅ PASSED' if results[scheme]['direction_head'] else '❌ FAILED'}")
    
    print("\n" + "="*80)
    
    # Check if any tests passed
    any_success = any(
        results[scheme]['simple_lstm'] or results[scheme]['direction_head'] 
        for scheme in schemes_to_test
    )
    
    if not any_success:
        print("\n⚠️  No models achieved reasonable accuracy on real market data.")
        print("This may indicate issues with initialization, architecture, or inherent market unpredictability.")
        print("Consider the recommendations from previous debugging sessions.")
    else:
        print("\n✅ At least one model configuration achieved reasonable performance!")
        print("Focus on the successful configurations for further development.")
