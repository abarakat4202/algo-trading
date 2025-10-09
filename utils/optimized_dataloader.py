"""
Optimized DataLoader utilities for faster training.

Key optimizations:
- Proper num_workers tuning
- Pin memory for GPU transfers
- Persistent workers to avoid startup overhead
- Prefetch factor optimization
- Non-blocking transfers
"""
import torch
from torch.utils.data import DataLoader, Dataset
import multiprocessing as mp
from typing import Dict, Any, Optional


def create_optimized_dataloader(dataset: Dataset,
                               batch_size: int,
                               config: Dict[str, Any],
                               is_train: bool = True,
                               **kwargs) -> DataLoader:
    """
    Create an optimized DataLoader with best practices for speed.
    
    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        config: Configuration dict
        is_train: Whether this is for training (affects shuffle)
        **kwargs: Additional DataLoader arguments
        
    Returns:
        Optimized DataLoader
    """
    training_config = config.get('training', {})
    
    # Determine optimal number of workers
    cpu_count = mp.cpu_count()
    configured_workers = training_config.get('cpu_workers', 4)
    
    # Best practice: 2-4 workers per GPU, but not more than CPU count - 1
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        optimal_workers = min(
            configured_workers,
            num_gpus * 4,  # 4 workers per GPU
            cpu_count - 1  # Leave one CPU free
        )
    else:
        # CPU only: use fewer workers
        optimal_workers = min(configured_workers, cpu_count // 2)
    
    # Ensure at least 1 worker
    num_workers = max(1, optimal_workers)
    
    # Prefetch factor (number of batches to prefetch per worker)
    prefetch_factor = training_config.get('prefetch_factor', 2)
    if num_workers == 0:
        prefetch_factor = None  # Not applicable for main process loading
    
    # Pin memory for faster GPU transfer (only if using GPU)
    pin_memory = torch.cuda.is_available() and training_config.get('pin_memory', True)
    
    # Persistent workers to avoid worker startup overhead
    persistent_workers = num_workers > 0 and training_config.get('persistent_workers', True)
    
    # Build DataLoader arguments
    dataloader_kwargs = {
        'batch_size': batch_size,
        'shuffle': False,  # Never shuffle time series data
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'persistent_workers': persistent_workers,
        'drop_last': is_train,  # Drop last incomplete batch for training
    }
    
    # Add prefetch_factor if applicable
    if prefetch_factor is not None and num_workers > 0:
        dataloader_kwargs['prefetch_factor'] = prefetch_factor
    
    # Override with any provided kwargs
    dataloader_kwargs.update(kwargs)
    
    # Create DataLoader
    dataloader = DataLoader(dataset, **dataloader_kwargs)
    
    return dataloader


def optimize_data_loading(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get optimized data loading configuration.
    
    Args:
        config: Full configuration dict
        
    Returns:
        Optimized parameters for data loading
    """
    training_config = config.get('training', {})
    hardware_config = config.get('hardware', {})
    
    # Detect hardware
    has_gpu = torch.cuda.is_available()
    cpu_count = mp.cpu_count()
    
    # Memory considerations
    if has_gpu:
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
        large_gpu = gpu_memory > 16  # More than 16GB
    else:
        large_gpu = False
    
    # Optimize based on hardware
    optimized = {
        'num_workers': min(
            training_config.get('cpu_workers', 4),
            cpu_count - 1,
            8 if large_gpu else 4
        ),
        'pin_memory': has_gpu,
        'persistent_workers': True,
        'prefetch_factor': 4 if large_gpu else 2,
        'non_blocking': has_gpu,  # For .to(device) calls
    }
    
    # Batch size recommendations
    if has_gpu:
        # Larger batches for GPU
        if large_gpu:
            optimized['recommended_batch_size'] = 128
        else:
            optimized['recommended_batch_size'] = 64
    else:
        # Smaller batches for CPU
        optimized['recommended_batch_size'] = 32
    
    return optimized


class CachedDataset(Dataset):
    """
    Dataset wrapper that caches data in memory for faster access.
    Useful for datasets that fit in memory.
    """
    
    def __init__(self, dataset: Dataset, cache_size: Optional[int] = None):
        """
        Args:
            dataset: Original dataset to wrap
            cache_size: Maximum number of items to cache (None = cache all)
        """
        self.dataset = dataset
        self.cache = {}
        self.cache_size = cache_size or len(dataset)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        
        # Load from original dataset
        item = self.dataset[idx]
        
        # Cache if under limit
        if len(self.cache) < self.cache_size:
            self.cache[idx] = item
            
        return item
    
    def clear_cache(self):
        """Clear the cache to free memory."""
        self.cache.clear()


def benchmark_dataloader(dataloader: DataLoader, num_batches: int = 10) -> float:
    """
    Benchmark DataLoader speed.
    
    Args:
        dataloader: DataLoader to benchmark
        num_batches: Number of batches to time
        
    Returns:
        Average time per batch in seconds
    """
    import time
    
    # Warmup
    for i, _ in enumerate(dataloader):
        if i >= 2:
            break
    
    # Benchmark
    start_time = time.time()
    for i, batch in enumerate(dataloader):
        if i >= num_batches:
            break
        # Simulate GPU transfer
        if torch.cuda.is_available():
            if isinstance(batch, (list, tuple)):
                for b in batch:
                    if isinstance(b, torch.Tensor):
                        b.cuda(non_blocking=True)
            elif isinstance(batch, torch.Tensor):
                batch.cuda(non_blocking=True)
    
    elapsed = time.time() - start_time
    avg_time = elapsed / min(num_batches, len(dataloader))
    
    return avg_time