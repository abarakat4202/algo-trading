#!/usr/bin/env python3
"""
Enhanced comprehensive test for the improved DirectionHead model.
Tests multiple architectures, loss functions, and classification schemes.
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
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, balanced_accuracy_score
import yaml
import time

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import target utilities
from utils.target_utils import (
    classify_direction, get_num_classes_for_scheme, 
    get_class_names_for_scheme, get_class_distribution
)
from utils.model_utils import DirectionHead


def load_ohlc_data_enhanced(file_path, seq_len=32, direction_threshold=0.001, 
                           classification_scheme='binary', strong_threshold=None,
                           n_samples=None):
    """Enhanced data loading with feature engineering."""
    print(f"Loading data from {file_path}...")
    print(f"Classification scheme: {classification_scheme}")
    
    # Load CSV with semicolon delimiter
    df = pd.read_csv(file_path, delimiter=';')
    print(f"Loaded {len(df)} rows")
    
    if n_samples:
        df = df.tail(n_samples)  # Use recent data
        print(f"Using last {n_samples} samples")
    
    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Enhanced feature engineering
    features = []
    
    # Basic OHLC features
    features.extend([
        df['open'].values, df['high'].values, 
        df['low'].values, df['close'].values
    ])
    
    # Price relationships and ratios
    features.extend([
        (df['high'] - df['low']).values,  # Range
        (df['close'] - df['open']).values,  # Body
        ((df['high'] - df['low']) / df['close']).values,  # Range %
        ((df['close'] - df['open']) / df['open']).values,  # Return
        ((df['high'] - df['close']) / (df['high'] - df['low'] + 1e-8)).values,  # Upper shadow ratio
        ((df['open'] - df['low']) / (df['high'] - df['low'] + 1e-8)).values,   # Lower shadow ratio
    ])
    
    # Technical indicators with multiple timeframes
    for window in [3, 5, 10, 20, 50]:
        # Moving averages
        ma = df['close'].rolling(window=window).mean()
        features.append((df['close'] - ma).values)  # Distance from MA
        features.append(((df['close'] - ma) / ma).values)  # Relative distance from MA
        
        # Volatility measures
        volatility = df['close'].rolling(window=window).std()
        features.append(volatility.values)
        
        # RSI-like momentum
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / (loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        features.append(rsi.values)
    
    # Price position within recent range
    for window in [10, 20, 50]:
        high_max = df['high'].rolling(window=window).max()
        low_min = df['low'].rolling(window=window).min()
        position = (df['close'] - low_min) / (high_max - low_min + 1e-8)
        features.append(position.values)
    
    # Volume features if available
    if 'volume' in df.columns:
        features.append(df['volume'].values)
        for window in [5, 10, 20]:
            vol_ma = df['volume'].rolling(window=window).mean()
            features.append((df['volume'] / (vol_ma + 1e-8)).values)  # Volume ratio
    
    # Lagged returns
    for lag in [1, 2, 3, 5]:
        lagged_return = df['close'].pct_change(lag)
        features.append(lagged_return.values)
    
    # Time-based features
    df['hour'] = df['date'].dt.hour
    df['day_of_week'] = df['date'].dt.dayofweek
    features.extend([
        np.sin(2 * np.pi * df['hour'] / 24),  # Hour cyclical
        np.cos(2 * np.pi * df['hour'] / 24),
        np.sin(2 * np.pi * df['day_of_week'] / 7),  # Day cyclical
        np.cos(2 * np.pi * df['day_of_week'] / 7),
    ])
    
    # Stack features
    feature_matrix = np.column_stack(features)
    
    # Remove NaN rows
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    feature_matrix = feature_matrix[valid_mask]
    df_clean = df[valid_mask].reset_index(drop=True)
    
    print(f"Features shape after cleaning: {feature_matrix.shape}")
    
    # Create direction labels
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
    
    # Enhanced normalization
    scaler = StandardScaler()
    feature_matrix = scaler.fit_transform(feature_matrix)
    
    # Create sequences (if needed)
    if seq_len > 1:
        sequences = []
        labels = []
        
        for i in range(seq_len, len(feature_matrix)):
            sequences.append(feature_matrix[i-seq_len:i])
            labels.append(direction_labels[i])
        
        sequences = np.array(sequences, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        print(f"Final sequences shape: {sequences.shape}")
        print(f"Final labels shape: {labels.shape}")
        
        return sequences, labels, scaler
    else:
        print(f"Final features shape: {feature_matrix.shape}")
        print(f"Final labels shape: {direction_labels.shape}")
        
        return feature_matrix, direction_labels, scaler


def create_enhanced_config(classification_scheme='binary', direction_threshold=0.001, 
                          architecture='hybrid', loss_type='cross_entropy', **kwargs):
    """Create enhanced configuration for testing."""
    config = {
        'data': {
            'direction_classification': classification_scheme,
            'direction_threshold': direction_threshold
        },
        'training': {
            'use_feature_weighting': kwargs.get('use_feature_weighting', True),
            'loss_type': loss_type,
            'label_smoothing': kwargs.get('label_smoothing', 0.0),
            'focal_alpha': kwargs.get('focal_alpha', 1.0),
            'focal_gamma': kwargs.get('focal_gamma', 2.0),
            'center_direction_logits': kwargs.get('center_direction_logits', True),
            'logit_centering_eps': kwargs.get('logit_centering_eps', 1e-4),
            'temperature_scaling': kwargs.get('temperature_scaling', 1.0),
            'gradient_clip_value': kwargs.get('gradient_clip_value', 1.0)
        }
    }
    return config


def evaluate_model_performance(model, data_loader, device, class_names):
    """Comprehensive model evaluation."""
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            logits = model(X_batch)
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Calculate metrics
    accuracy = np.mean(np.array(all_predictions) == np.array(all_targets)) * 100
    balanced_acc = balanced_accuracy_score(all_targets, all_predictions) * 100
    f1 = f1_score(all_targets, all_predictions, average='weighted', zero_division=0) * 100
    precision = precision_score(all_targets, all_predictions, average='weighted', zero_division=0) * 100
    recall = recall_score(all_targets, all_predictions, average='weighted', zero_division=0) * 100
    
    # Class-wise metrics
    try:
        report = classification_report(all_targets, all_predictions, 
                                     target_names=class_names, output_dict=True)
    except:
        report = {}
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities,
        'classification_report': report
    }


def test_enhanced_direction_head(classification_scheme='binary', direction_threshold=0.001,
                                architecture='hybrid', loss_type='cross_entropy',
                                data_path="data/raw/xauusd_15m.csv", n_samples=50000, **kwargs):
    """Test enhanced DirectionHead with comprehensive evaluation."""
    
    print(f"\n{'='*80}")
    print(f"TESTING ENHANCED DIRECTION HEAD")
    print(f"Architecture: {architecture}, Loss: {loss_type}, Scheme: {classification_scheme}")
    print(f"{'='*80}")
    
    # Load data
    strong_threshold = direction_threshold * 2.0 if classification_scheme == 'multi_class' else None
    X, y, scaler = load_ohlc_data_enhanced(
        data_path, seq_len=1, 
        direction_threshold=direction_threshold,
        classification_scheme=classification_scheme,
        strong_threshold=strong_threshold,
        n_samples=n_samples
    )
    
    # Split data chronologically
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    print(f"Training shape: {X_train.shape}, Validation shape: {X_val.shape}")
    
    # Get configuration
    config = create_enhanced_config(
        classification_scheme=classification_scheme,
        direction_threshold=direction_threshold,
        architecture=architecture,
        loss_type=loss_type,
        **kwargs
    )
    
    # Create model
    n_features = X_train.shape[-1]
    model = DirectionHead(
        input_dim=n_features, 
        config=config, 
        dropout=kwargs.get('dropout', 0.2),
        architecture=architecture
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device}")
    
    # Calculate class weights to handle imbalance
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    total_samples = len(y_train)
    class_weights = torch.FloatTensor([total_samples / (len(unique_classes) * count) for count in class_counts]).to(device)
    
    print(f"Class weights: {dict(zip(unique_classes, class_weights.cpu().numpy()))}")
    
    # Setup training
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=kwargs.get('learning_rate', 0.001),
        weight_decay=kwargs.get('weight_decay', 0.01)
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    # Create data loaders
    batch_size = kwargs.get('batch_size', 128)
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Training variables
    num_epochs = kwargs.get('num_epochs', 50)
    best_val_acc = 0
    best_model_state = None
    patience_counter = 0
    early_stopping_patience = kwargs.get('early_stopping_patience', 10)
    
    class_names = get_class_names_for_scheme(classification_scheme)
    num_classes = len(class_names)
    
    print(f"\nTraining for {num_epochs} epochs...")
    
    # Training loop
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            
            # Use class-weighted loss function
            if hasattr(model, 'compute_loss') and model.loss_type == 'focal':
                loss = model.compute_loss(logits, y_batch)
            else:
                loss = nn.CrossEntropyLoss(weight=class_weights)(logits, y_batch)
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 
                                         model.gradient_clip_value if hasattr(model, 'gradient_clip_value') else 1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        val_metrics = evaluate_model_performance(model, val_loader, device, class_names)
        val_acc = val_metrics['balanced_accuracy']  # Use balanced accuracy for fair evaluation
        val_raw_acc = val_metrics['accuracy']
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        epoch_time = time.time() - start_time
        
        # Print epoch results
        if epoch % 5 == 0 or epoch < 10:
            print(f"Epoch {epoch+1:3d}: Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.2f}%, Val Balanced: {val_acc:.2f}%, "
                  f"Val Raw: {val_raw_acc:.2f}%, F1: {val_metrics['f1_score']:.2f}%, Time: {epoch_time:.1f}s")
            
            # Print class distribution
            val_pred_counts = np.bincount(val_metrics['predictions'], minlength=num_classes)
            val_target_counts = np.bincount(val_metrics['targets'], minlength=num_classes)
            
            print(f"   📊 Val Predictions: " + 
                  ", ".join([f"{name}={count}" for name, count in zip(class_names, val_pred_counts)]))
            print(f"   📊 Val Targets:     " + 
                  ", ".join([f"{name}={count}" for name, count in zip(class_names, val_target_counts)]))
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        # Check for class collapse
        unique_predictions = np.unique(val_metrics['predictions'])
        if len(unique_predictions) < num_classes:
            print(f"   ⚠️  CLASS COLLAPSE! Only predicting classes: {unique_predictions}")
            # Continue training to see if it recovers
        
        # Success condition - require both balanced accuracy AND all classes predicted
        target_balanced_acc = max(35.0, 100.0 / num_classes + 5.0)  # Adaptive target based on classes
        if val_acc >= target_balanced_acc and len(unique_predictions) >= num_classes:
            print(f"✅ SUCCESS! Target balanced accuracy reached: {val_acc:.2f}% with all classes predicted")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    final_metrics = evaluate_model_performance(model, val_loader, device, class_names)
    
    print(f"\n{'='*50}")
    print(f"FINAL RESULTS:")
    print(f"{'='*50}")
    print(f"Best Validation Balanced Accuracy: {best_val_acc:.2f}%")
    print(f"Final Validation Accuracy (Raw): {final_metrics['accuracy']:.2f}%")
    print(f"Final Validation Balanced Accuracy: {final_metrics['balanced_accuracy']:.2f}%")
    print(f"F1 Score: {final_metrics['f1_score']:.2f}%")
    print(f"Precision: {final_metrics['precision']:.2f}%")
    print(f"Recall: {final_metrics['recall']:.2f}%")
    
    # Check for class collapse in final results
    final_unique_preds = len(np.unique(final_metrics['predictions']))
    if final_unique_preds < num_classes:
        print(f"⚠️  FINAL RESULT: Class collapse detected - only {final_unique_preds}/{num_classes} classes predicted")
    else:
        print(f"✅ FINAL RESULT: All {num_classes} classes successfully predicted")
    
    # Feature importance if available
    if hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
        top_features = torch.topk(importance, k=min(10, len(importance)))
        print(f"\nTop 10 Feature Importances:")
        for i, (idx, weight) in enumerate(zip(top_features.indices, top_features.values)):
            print(f"  {i+1}. Feature {idx.item()}: {weight.item():.4f}")
    
    return {
        'best_accuracy': best_val_acc,
        'final_accuracy': final_metrics['accuracy'],
        'metrics': final_metrics,
        'model': model,
        'config': config
    }


def run_comprehensive_test():
    """Run comprehensive tests across multiple configurations."""
    
    print("="*100)
    print("COMPREHENSIVE ENHANCED DIRECTION HEAD TESTING")
    print("="*100)
    
    # Test configurations
    test_configs = [
        # Binary classification tests
        # {
        #     'classification_scheme': 'binary',
        #     'direction_threshold': 0.0005,
        #     'architecture': 'hybrid',
        #     'loss_type': 'cross_entropy',
        #     'learning_rate': 0.001,
        #     'target_accuracy': 52.5
        # },
        # {
        #     'classification_scheme': 'binary',
        #     'direction_threshold': 0.0005,
        #     'architecture': 'hybrid',
        #     'loss_type': 'focal',
        #     'focal_gamma': 2.0,
        #     'learning_rate': 0.001,
        #     'target_accuracy': 52.5
        # },
        # {
        #     'classification_scheme': 'binary',
        #     'direction_threshold': 0.001,
        #     'architecture': 'residual',
        #     'loss_type': 'cross_entropy',
        #     'learning_rate': 0.002,
        #     'target_accuracy': 52.5
        # },
        
        # Ternary classification tests with better balance
        {
            'classification_scheme': 'ternary',
            'direction_threshold': 0.002,  # Larger threshold for better balance
            'architecture': 'hybrid',
            'loss_type': 'cross_entropy',
            'learning_rate': 0.002,
            'target_accuracy': 40.0,
            'num_epochs': 30,
            'early_stopping_patience': 8
        },
        {
            'classification_scheme': 'ternary',
            'direction_threshold': 0.0005,
            'architecture': 'attention',
            'loss_type': 'label_smoothing',
            'label_smoothing': 0.1,
            'learning_rate': 0.001,
            'target_accuracy': 40.0
        },
        
        # Multi-class tests
        {
            'classification_scheme': 'multi_class',
            'direction_threshold': 0.001,
            'architecture': 'hybrid',
            'loss_type': 'focal',
            'focal_gamma': 1.5,
            'learning_rate': 0.0005,
            'target_accuracy': 35.0
        }
    ]
    
    results = {}
    
    for i, config in enumerate(test_configs):
        test_name = f"{config['classification_scheme']}_{config['architecture']}_{config['loss_type']}"
        print(f"\n{'='*80}")
        print(f"TEST {i+1}/{len(test_configs)}: {test_name}")
        print(f"{'='*80}")
        
        try:
            result = test_enhanced_direction_head(**config)
            results[test_name] = result
            
            success = result['best_accuracy'] >= config['target_accuracy']
            print(f"✅ {'SUCCESS' if success else 'PARTIAL SUCCESS'}: {result['best_accuracy']:.2f}%")
            
        except Exception as e:
            print(f"❌ TEST FAILED: {str(e)}")
            results[test_name] = {'error': str(e), 'best_accuracy': 0}
    
    # Summary
    print("\n" + "="*100)
    print("COMPREHENSIVE TEST SUMMARY")
    print("="*100)
    
    successful_tests = []
    for test_name, result in results.items():
        if 'error' not in result:
            acc = result['best_accuracy']
            print(f"{test_name:40s}: {acc:6.2f}%")
            if acc >= 52.0:  # Reasonable threshold for real market data
                successful_tests.append((test_name, acc))
        else:
            print(f"{test_name:40s}: ERROR - {result['error']}")
    
    if successful_tests:
        print(f"\n🎉 SUCCESSFUL CONFIGURATIONS:")
        for test_name, acc in sorted(successful_tests, key=lambda x: x[1], reverse=True):
            print(f"  {test_name}: {acc:.2f}%")
    else:
        print(f"\n⚠️  No configurations achieved >52% accuracy.")
        print(f"This aligns with previous findings about XAU/USD 15-minute predictability limits.")
        print(f"Consider testing with:")
        print(f"  - Longer prediction horizons (1-4 hours)")
        print(f"  - External features (sentiment, correlations)")
        print(f"  - Ensemble methods")
    
    return results


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run comprehensive test
    results = run_comprehensive_test()
