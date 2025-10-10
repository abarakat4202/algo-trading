import torch
import numpy as np
from core import app
from scripts.train_fixed import Trainer

# Quick test to diagnose class collapse
def test_class_collapse():
    print("Testing class collapse diagnosis...")
    
    # Initialize trainer
    trainer = Trainer()
    
    # Prepare data
    trainer.prepare_data()
    
    # Create models
    trainer.create_models()
    
    # Get the model
    model_name = 'tft'
    model = trainer.models[model_name]
    
    # Get a small batch of data
    X_train, y_dir_train, _, _ = trainer.data['train']
    X_sample = torch.FloatTensor(X_train[:32]).to(trainer.device)
    y_sample = torch.LongTensor(y_dir_train[:32]).to(trainer.device)
    
    print(f"\nTarget distribution in sample: {np.bincount(y_dir_train[:32])}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        outputs = model(X_sample)
        
        if 'direction' in outputs:
            logits = outputs['direction']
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
                print(f"    Logits: {logits[i].tolist()}")
                print(f"    Probs: {probs[i].tolist()}")
                print(f"    Pred: {preds[i].item()}, True: {y_sample[i].item()}")
            
            pred_dist = torch.bincount(preds, minlength=3)
            print(f"\nPrediction distribution: {pred_dist.tolist()}")
            
            # Check if DirectionHead exists
            if hasattr(model, 'prediction_heads'):
                direction_head = model.prediction_heads.get('direction')
                if direction_head:
                    print(f"\nDirectionHead configuration:")
                    print(f"  Architecture: {direction_head.architecture}")
                    print(f"  Num classes: {direction_head.num_classes}")
                    print(f"  Temperature: {direction_head.temperature_scaling}")
                    print(f"  Center logits: {direction_head.center_logits}")
                    print(f"  Use margin: {direction_head.use_margin}")

if __name__ == "__main__":
    test_class_collapse()