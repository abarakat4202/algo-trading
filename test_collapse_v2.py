import torch
import torch.nn as nn
import numpy as np
from utils.model_utils import DirectionHead
from core import app

# Test DirectionHead initialization directly
def test_direction_head():
    print("Testing DirectionHead initialization...")
    
    # Create config
    config = {
        'data': {'direction_classification': 'ternary'},
        'training': {
            'use_direction_margin': False,
            'use_weight_norm_direction': False,
            'adaptive_temperature': False,
            'temperature_scaling': 1.0,
            'center_direction_logits': False,
        }
    }
    
    # Create DirectionHead
    input_dim = 187
    direction_head = DirectionHead(input_dim, config, dropout=0.1)
    
    print(f"DirectionHead created with {direction_head.num_classes} classes")
    
    # Create dummy input
    batch_size = 32
    x = torch.randn(batch_size, input_dim)
    
    # Forward pass
    with torch.no_grad():
        logits = direction_head(x)
        
        print(f"\nLogit statistics:")
        print(f"  Shape: {logits.shape}")
        print(f"  Mean: {logits.mean().item():.3f}")
        print(f"  Std: {logits.std().item():.3f}")
        print(f"  Min: {logits.min().item():.3f}")
        print(f"  Max: {logits.max().item():.3f}")
        
        # Check predictions
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(logits, dim=-1)
        
        print(f"\nFirst 5 samples:")
        for i in range(min(5, len(logits))):
            print(f"  Sample {i}:")
            print(f"    Logits: {[f'{v:.3f}' for v in logits[i].tolist()]}")
            print(f"    Probs: {[f'{v:.3f}' for v in probs[i].tolist()]}")
            print(f"    Pred: {preds[i].item()}")
        
        pred_dist = torch.bincount(preds, minlength=3)
        print(f"\nPrediction distribution: {pred_dist.tolist()}")
        
        # Check final layer weights
        if direction_head.architecture == 'mlp':
            final_layer = direction_head.head[-1]
        elif direction_head.architecture == 'hybrid':
            final_layer = direction_head.fusion[-1]
        else:
            final_layer = None
            
        if final_layer:
            print(f"\nFinal layer statistics:")
            print(f"  Weight shape: {final_layer.weight.shape}")
            print(f"  Weight mean: {final_layer.weight.mean().item():.3f}")
            print(f"  Weight std: {final_layer.weight.std().item():.3f}")
            if final_layer.bias is not None:
                print(f"  Bias: {[f'{v:.3f}' for v in final_layer.bias.tolist()]}")

if __name__ == "__main__":
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    test_direction_head()