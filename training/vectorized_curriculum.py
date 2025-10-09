"""
Vectorized, time-aware curriculum learning implementation.

Fixes:
- Maintains temporal order (no random sampling)
- Efficient vectorized operations 
- Progressive sequence length increase
- No data leakage across temporal boundaries
"""
import torch
import numpy as np
from typing import Dict, Any, Tuple, Optional


class VectorizedCurriculumLearner:
    """Efficient, time-aware curriculum learning for financial time series."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.current_stage = 0
        
        # Get curriculum configuration
        training_config = config.get('training', {})
        self.enabled = training_config.get('use_curriculum_learning', False)
        
        # Curriculum stages with progressive difficulty
        self.stages = training_config.get('curriculum_stages', [
            {
                'name': 'low_volatility',
                'vol_threshold': 0.01,
                'sequence_fraction': 0.5,  # Use 50% of sequence length
                'data_fraction': 0.3,      # Use 30% of data (early periods)
                'epochs': 10
            },
            {
                'name': 'medium_volatility',
                'vol_threshold': 0.02,
                'sequence_fraction': 0.75,  # Use 75% of sequence length
                'data_fraction': 0.6,       # Use 60% of data
                'epochs': 15
            },
            {
                'name': 'high_volatility',
                'vol_threshold': 0.05,
                'sequence_fraction': 1.0,   # Full sequence length
                'data_fraction': 0.8,       # Use 80% of data
                'epochs': 15
            },
            {
                'name': 'all_data',
                'vol_threshold': float('inf'),
                'sequence_fraction': 1.0,   # Full sequence
                'data_fraction': 1.0,       # All data
                'epochs': 20
            }
        ])
        
        # Cache for efficiency
        self._stage_cache = {}
        
    def get_curriculum_data(self, 
                           X: torch.Tensor, 
                           y_direction: torch.Tensor,
                           y_ohlc: torch.Tensor, 
                           y_volatility: torch.Tensor, 
                           epoch: int,
                           batch_idx: Optional[int] = None) -> Tuple[torch.Tensor, ...]:
        """
        Get curriculum-filtered data maintaining temporal order.
        
        Key improvements:
        1. No random sampling - maintains chronological order
        2. Progressive sequence length increase
        3. Vectorized operations for efficiency
        4. Optional batch-level progression
        """
        if not self.enabled:
            return X, y_direction, y_ohlc, y_volatility
        
        # Determine current stage
        stage_idx = self._get_stage_index(epoch)
        stage = self.stages[stage_idx]
        
        # All data stage - return as is
        if stage['data_fraction'] >= 1.0 and stage['sequence_fraction'] >= 1.0:
            return X, y_direction, y_ohlc, y_volatility
        
        batch_size, seq_len, n_features = X.shape
        
        # 1. Apply sequence length curriculum (truncate sequences)
        if stage['sequence_fraction'] < 1.0:
            new_seq_len = max(1, int(seq_len * stage['sequence_fraction']))
            # Take the most recent part of the sequence (more relevant)
            X = X[:, -new_seq_len:, :]
        
        # 2. Apply volatility-based filtering (vectorized)
        if stage['vol_threshold'] < float('inf'):
            # Calculate mean volatility per sample
            sample_volatility = y_volatility.mean(dim=-1)  # [batch_size]
            
            # Create mask for samples below threshold
            low_vol_mask = sample_volatility <= stage['vol_threshold']
            
            # Apply data fraction constraint (take earliest samples for stability)
            n_samples_to_use = int(batch_size * stage['data_fraction'])
            
            if low_vol_mask.sum() >= n_samples_to_use:
                # Enough low volatility samples
                low_vol_indices = torch.where(low_vol_mask)[0]
                # Take first n samples (maintains temporal order)
                selected_indices = low_vol_indices[:n_samples_to_use]
            else:
                # Not enough low vol samples, include some higher vol
                low_vol_indices = torch.where(low_vol_mask)[0]
                high_vol_indices = torch.where(~low_vol_mask)[0]
                
                # Take all low vol + some high vol (chronologically)
                n_high_vol_needed = n_samples_to_use - len(low_vol_indices)
                selected_high_vol = high_vol_indices[:n_high_vol_needed]
                
                # Combine and sort to maintain temporal order
                selected_indices = torch.cat([low_vol_indices, selected_high_vol])
                selected_indices = selected_indices.sort()[0]
            
            # Ensure we have the right number of samples
            if len(selected_indices) < batch_size:
                # Pad with last valid indices if needed
                pad_size = batch_size - len(selected_indices)
                pad_indices = torch.full((pad_size,), selected_indices[-1], device=X.device)
                selected_indices = torch.cat([selected_indices, pad_indices])
            
            # Apply selection
            X = X[selected_indices]
            y_direction = y_direction[selected_indices]
            y_ohlc = y_ohlc[selected_indices]
            y_volatility = y_volatility[selected_indices]
        
        return X, y_direction, y_ohlc, y_volatility
    
    def _get_stage_index(self, epoch: int) -> int:
        """Get current stage index based on epoch."""
        cumulative_epochs = 0
        for i, stage in enumerate(self.stages):
            cumulative_epochs += stage['epochs']
            if epoch < cumulative_epochs:
                return i
        return len(self.stages) - 1
    
    def get_stage_info(self, epoch: int) -> Dict[str, Any]:
        """Get current curriculum stage information."""
        stage_idx = self._get_stage_index(epoch)
        stage = self.stages[stage_idx]
        
        # Calculate progress within stage
        prev_epochs = sum(s['epochs'] for s in self.stages[:stage_idx])
        stage_progress = (epoch - prev_epochs) / stage['epochs']
        
        return {
            'stage': stage_idx,
            'stage_name': stage['name'],
            'stage_progress': stage_progress,
            'total_stages': len(self.stages),
            'vol_threshold': stage['vol_threshold'],
            'sequence_fraction': stage['sequence_fraction'],
            'data_fraction': stage['data_fraction']
        }
    
    def should_update_dataloader(self, epoch: int) -> bool:
        """Check if DataLoader should be updated for new stage."""
        if epoch == 0:
            return False
        
        current_stage = self._get_stage_index(epoch)
        prev_stage = self._get_stage_index(epoch - 1)
        
        # Update if stage changed and data fraction increased
        if current_stage != prev_stage:
            return (self.stages[current_stage]['data_fraction'] > 
                   self.stages[prev_stage]['data_fraction'])
        
        return False