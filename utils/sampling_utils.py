"""
Utility functions for balanced sampling and data loading.
Helps address class imbalance in training data.
"""
import torch
from torch.utils.data import Sampler, Dataset
import numpy as np
from typing import Dict, Any, List, Optional, Iterator
from collections import Counter
import logging
from utils.target_utils import get_num_classes_for_scheme, get_class_distribution


class BalancedRandomSampler(Sampler):
    """
    Balanced random sampler for addressing class imbalance.
    
    Features:
    - Equal sampling probability for all classes
    - Configurable replacement strategy
    - Support for different balancing methods
    """
    
    def __init__(self, 
                 targets: np.ndarray,
                 config: Dict[str, Any],
                 replacement: bool = True,
                 num_samples: Optional[int] = None):
        """
        Initialize balanced sampler.
        
        Args:
            targets: Array of target labels
            config: System configuration
            replacement: Whether to sample with replacement
            num_samples: Number of samples per epoch (defaults to dataset size)
        """
        self.targets = targets
        self.config = config
        self.replacement = replacement
        
        # Get classification scheme info
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        # Calculate class indices
        self.class_indices = {}
        for i in range(self.num_classes):
            self.class_indices[i] = np.where(targets == i)[0]
        
        # Set number of samples
        if num_samples is None:
            self.num_samples = len(targets)
        else:
            self.num_samples = num_samples
        
        # Calculate samples per class
        self.samples_per_class = self.num_samples // self.num_classes
        
        self.logger = logging.getLogger(__name__)
        
        # Log class distribution
        distribution = get_class_distribution(targets, self.direction_scheme)
        self.logger.info(f"BalancedRandomSampler initialized:")
        self.logger.info(f"  Original imbalance ratio: {distribution['imbalance_ratio']:.2f}")
        self.logger.info(f"  Samples per class: {self.samples_per_class}")
        self.logger.info(f"  Replacement: {replacement}")
        
    def __iter__(self) -> Iterator[int]:
        """Generate balanced sample indices."""
        indices = []
        
        for class_idx in range(self.num_classes):
            class_indices = self.class_indices[class_idx]
            
            if len(class_indices) == 0:
                # No samples for this class - skip
                continue
            
            if self.replacement or len(class_indices) >= self.samples_per_class:
                # Sample with replacement or enough samples available
                sampled_indices = np.random.choice(
                    class_indices, 
                    size=self.samples_per_class, 
                    replace=self.replacement
                )
            else:
                # Not enough samples - use all available and pad with repetitions
                repeats = self.samples_per_class // len(class_indices)
                remainder = self.samples_per_class % len(class_indices)
                
                sampled_indices = np.tile(class_indices, repeats)
                if remainder > 0:
                    extra_indices = np.random.choice(class_indices, size=remainder, replace=False)
                    sampled_indices = np.concatenate([sampled_indices, extra_indices])
            
            indices.extend(sampled_indices.tolist())
        
        # Shuffle the combined indices
        np.random.shuffle(indices)
        
        return iter(indices)
    
    def __len__(self) -> int:
        """Return the number of samples per epoch."""
        return self.num_samples


class StratifiedBatchSampler(Sampler):
    """
    Batch sampler that yields per-batch balanced class samples.
    Ensures each batch contains approximately the same number of samples per class.
    Sampling is with replacement to satisfy exact batch sizes.
    """

    def __init__(self,
                 targets: np.ndarray,
                 config: Dict[str, Any],
                 batch_size: int):
        self.targets = targets
        self.config = config
        self.batch_size = batch_size
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)

        # Build index lists per class
        self.class_indices = []
        for c in range(self.num_classes):
            idx = np.where(targets == c)[0]
            if len(idx) == 0:
                # Avoid empty class by including a dummy index that will be ignored by replacement sampling
                idx = np.array([], dtype=int)
            self.class_indices.append(idx)

        # Samples per class in each batch
        self.per_class = max(1, self.batch_size // self.num_classes)
        # Adjust batch size to be divisible if needed (last few samples are discarded by DataLoader drop_last=False)
        self.effective_batch = self.per_class * self.num_classes

        # Estimate number of batches per epoch ~ len(targets) / batch_size
        self.num_batches = max(1, int(np.ceil(len(targets) / float(self.effective_batch))))

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng()
        for _ in range(self.num_batches):
            batch_idx = []
            for c in range(self.num_classes):
                cls_idx = self.class_indices[c]
                if cls_idx.size == 0:
                    # If class missing, sample from all indices to keep size
                    pick = rng.integers(low=0, high=len(self.targets), size=self.per_class)
                else:
                    pick = rng.choice(cls_idx, size=self.per_class, replace=True)
                batch_idx.extend(pick.tolist())
            rng.shuffle(batch_idx)
            yield batch_idx

    def __len__(self) -> int:
        return self.num_batches

class WeightedRandomSampler(Sampler):
    """
    Weighted random sampler with automatic weight calculation.
    
    Features:
    - Automatic class weight calculation
    - Different weighting strategies
    - Smooth balancing (less aggressive than balanced sampler)
    """
    
    def __init__(self,
                 targets: np.ndarray,
                 config: Dict[str, Any],
                 weight_method: str = 'inverse_freq',
                 num_samples: Optional[int] = None):
        """
        Initialize weighted sampler.
        
        Args:
            targets: Array of target labels
            config: System configuration
            weight_method: Method for calculating weights
            num_samples: Number of samples per epoch
        """
        self.targets = targets
        self.config = config
        self.weight_method = weight_method
        
        # Get classification scheme info
        self.direction_scheme = config['data'].get('direction_classification', 'multi_class')
        self.num_classes = get_num_classes_for_scheme(self.direction_scheme)
        
        # Calculate sample weights
        self.weights = self._calculate_sample_weights()
        
        # Set number of samples
        if num_samples is None:
            self.num_samples = len(targets)
        else:
            self.num_samples = num_samples
        
        self.logger = logging.getLogger(__name__)
        
        # Log weight statistics
        unique_weights = np.unique(self.weights)
        self.logger.info(f"WeightedRandomSampler initialized:")
        self.logger.info(f"  Weight method: {weight_method}")
        self.logger.info(f"  Unique weights: {unique_weights}")
        self.logger.info(f"  Weight range: [{self.weights.min():.4f}, {self.weights.max():.4f}]")
    
    def _calculate_sample_weights(self) -> np.ndarray:
        """Calculate weights for each sample."""
        class_counts = Counter(self.targets)
        total_samples = len(self.targets)
        
        # Calculate class weights
        class_weights = {}
        
        if self.weight_method == 'inverse_freq':
            # Inverse frequency weighting
            for class_idx in range(self.num_classes):
                count = class_counts.get(class_idx, 1)  # Avoid division by zero
                class_weights[class_idx] = total_samples / (self.num_classes * count)
        
        elif self.weight_method == 'sqrt_inverse_freq':
            # Square root of inverse frequency (smoother)
            for class_idx in range(self.num_classes):
                count = class_counts.get(class_idx, 1)
                class_weights[class_idx] = np.sqrt(total_samples / (self.num_classes * count))
        
        elif self.weight_method == 'log_inverse_freq':
            # Log of inverse frequency (even smoother)
            for class_idx in range(self.num_classes):
                count = class_counts.get(class_idx, 1)
                class_weights[class_idx] = np.log(total_samples / count + 1)
        
        else:
            raise ValueError(f"Unknown weight method: {self.weight_method}")
        
        # Create sample weights
        sample_weights = np.zeros(len(self.targets))
        for i, target in enumerate(self.targets):
            sample_weights[i] = class_weights[target]
        
        return sample_weights
    
    def __iter__(self) -> Iterator[int]:
        """Generate weighted sample indices."""
        # Convert weights to torch tensor for multinomial sampling
        weights_tensor = torch.tensor(self.weights, dtype=torch.float)
        
        # Sample indices
        indices = torch.multinomial(
            weights_tensor, 
            num_samples=self.num_samples, 
            replacement=True
        )
        
        return iter(indices.tolist())
    
    def __len__(self) -> int:
        """Return the number of samples per epoch."""
        return self.num_samples


def create_balanced_dataloader(dataset: Dataset,
                             targets: np.ndarray,
                             config: Dict[str, Any],
                             batch_size: int,
                             sampler_type: str = 'balanced',
                             **kwargs) -> torch.utils.data.DataLoader:
    """
    Create a data loader with balanced sampling.
    
    Args:
        dataset: PyTorch dataset
        targets: Array of target labels
        config: System configuration
        batch_size: Batch size
        sampler_type: Type of sampler ('balanced', 'weighted', 'none')
        **kwargs: Additional arguments for DataLoader
        
    Returns:
        DataLoader with balanced sampling
    """
    logger = logging.getLogger(__name__)
    
    # Check if balancing is needed
    direction_scheme = config['data'].get('direction_classification', 'multi_class')
    distribution = get_class_distribution(targets, direction_scheme)
    
    logger.info(f"Creating dataloader with {sampler_type} sampling:")
    logger.info(f"  Dataset size: {len(dataset)}")
    logger.info(f"  Imbalance ratio: {distribution['imbalance_ratio']:.2f}")
    
    # Create sampler based on type and imbalance
    sampler = None
    batch_sampler = None
    # CRITICAL FIX: Never shuffle time series data!
    shuffle = False  # Always False for time series
    kwargs.pop('shuffle', None)  # Remove shuffle from kwargs if present
    
    # Log warning about time series ordering
    logger.warning("⚠️ TIME SERIES DATA: Shuffling disabled to preserve temporal order")
    
    force_batch_balance = config.get('training', {}).get('force_batch_balance', False)
    if sampler_type == 'balanced' and force_batch_balance:
        # Use stratified batch sampler for strict per-batch class balance
        # Note: This maintains chronological order within each batch
        batch_sampler = StratifiedBatchSampler(targets=np.asarray(targets), config=config, batch_size=batch_size)
        shuffle = False
        logger.info("Using StratifiedBatchSampler (maintains temporal order)")
    elif sampler_type == 'balanced':
        # For time series: use sequential sampling with class weighting instead
        logger.warning("Balanced sampling requested but using sequential order for time series")
        shuffle = False
        sampler = None  # Use default sequential sampling
        
    elif sampler_type == 'weighted' and distribution['imbalance_ratio'] > 1.5:
        # For time series: use loss weighting instead of sample weighting
        logger.warning("Weighted sampling requested but using sequential order for time series")
        shuffle = False
        sampler = None  # Use default sequential sampling
        
    elif sampler_type == 'none' or distribution['imbalance_ratio'] <= 1.5:
        # Use standard sampling for balanced data
        logger.info("Using standard random sampling (data is balanced)")
    
    else:
        logger.info(f"Unknown sampler type: {sampler_type}, using standard sampling")
    
    # Create DataLoader
    if batch_sampler is not None:
        # Remove multiprocessing-only kwargs when num_workers==0
        if kwargs.get('num_workers', 0) == 0:
            kwargs.pop('prefetch_factor', None)
            kwargs.pop('persistent_workers', None)
            kwargs.pop('pin_memory', None)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            **kwargs
        )
    else:
        # Remove multiprocessing-only kwargs when num_workers==0
        if kwargs.get('num_workers', 0) == 0:
            kwargs.pop('prefetch_factor', None)
            kwargs.pop('persistent_workers', None)
            kwargs.pop('pin_memory', None)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=shuffle,
            **kwargs
        )
    
    return dataloader


def analyze_batch_balance(batch_targets: torch.Tensor,
                         config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze class balance in a batch.
    
    Args:
        batch_targets: Batch of target labels
        config: System configuration
        
    Returns:
        Dictionary with balance statistics
    """
    if isinstance(batch_targets, torch.Tensor):
        targets = batch_targets.detach().cpu().numpy()
    else:
        targets = batch_targets
    
    direction_scheme = config['data'].get('direction_classification', 'multi_class')
    distribution = get_class_distribution(targets, direction_scheme)
    
    return {
        'batch_size': len(targets),
        'class_distribution': distribution,
        'is_balanced': distribution['imbalance_ratio'] <= 2.0,
        'entropy': -sum(
            (info['count'] / len(targets)) * np.log(info['count'] / len(targets) + 1e-10)
            for info in distribution.values() if isinstance(info, dict) and info['count'] > 0
        )
    }

