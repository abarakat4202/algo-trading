"""
Fix for balanced sampling with time series data

ISSUE: BalancedRandomSampler and StratifiedBatchSampler can shuffle time order
SOLUTION: Use time-aware balanced sampling that maintains chronological order
"""

import torch
from torch.utils.data import Sampler, DataLoader
import numpy as np
from typing import Iterator, List


class TimeAwareBalancedSampler(Sampler):
    """
    Time-aware balanced sampler that maintains chronological order.
    
    Instead of random sampling, it:
    1. Divides data into time windows
    2. Ensures balanced class representation within each window
    3. Maintains strict time ordering
    """
    
    def __init__(self, targets: np.ndarray, window_size: int = 1000, min_samples_per_class: int = 10):
        self.targets = targets
        self.window_size = window_size
        self.min_samples_per_class = min_samples_per_class
        self.num_samples = len(targets)
        
        # Get unique classes
        self.classes = np.unique(targets)
        self.num_classes = len(self.classes)
        
        # Create time windows
        self.windows = []
        for start in range(0, self.num_samples, window_size):
            end = min(start + window_size, self.num_samples)
            self.windows.append((start, end))
    
    def __iter__(self) -> Iterator[int]:
        indices = []
        
        for start, end in self.windows:
            window_targets = self.targets[start:end]
            window_indices = np.arange(start, end)
            
            # Check class distribution in window
            class_counts = {cls: np.sum(window_targets == cls) for cls in self.classes}
            
            # If window is reasonably balanced, use all samples
            min_count = min(class_counts.values())
            max_count = max(class_counts.values())
            
            if min_count > 0 and max_count / min_count < 3:  # Imbalance ratio < 3
                indices.extend(window_indices)
            else:
                # Undersample majority classes to balance
                balanced_indices = []
                target_count = max(min_count, self.min_samples_per_class)
                
                for cls in self.classes:
                    cls_mask = window_targets == cls
                    cls_indices = window_indices[cls_mask]
                    
                    if len(cls_indices) <= target_count:
                        balanced_indices.extend(cls_indices)
                    else:
                        # Take evenly spaced samples to maintain time order
                        step = len(cls_indices) // target_count
                        selected = cls_indices[::step][:target_count]
                        balanced_indices.extend(selected)
                
                # Sort to maintain chronological order
                balanced_indices.sort()
                indices.extend(balanced_indices)
        
        return iter(indices)
    
    def __len__(self) -> int:
        # Approximate length (will vary based on balancing)
        return self.num_samples


def create_time_aware_balanced_dataloader(dataset, targets, config, batch_size, **kwargs):
    """Create a time-aware balanced data loader."""
    
    # Use time-aware sampler
    sampler = TimeAwareBalancedSampler(
        targets=np.asarray(targets),
        window_size=config.get('training', {}).get('balance_window_size', 1000),
        min_samples_per_class=config.get('training', {}).get('min_samples_per_class', 10)
    )
    
    # Remove shuffle from kwargs if present
    kwargs.pop('shuffle', None)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        **kwargs
    )