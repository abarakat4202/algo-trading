"""
Fix for SWA batch normalization update

ISSUE: SWA finalize() doesn't update batch norm statistics
SOLUTION: Implement proper BN update with data loader
"""

class FixedStochasticWeightAveraging:
    """Fixed SWA implementation with proper batch norm updates."""
    
    def __init__(self, model: nn.Module, swa_start: float = 0.75, swa_lr: float = 0.01):
        self.model = model
        self.swa_model = optim.swa_utils.AveragedModel(model)
        self.swa_start = swa_start
        self.swa_lr = swa_lr
        self.swa_scheduler = None
        
    def setup_scheduler(self, optimizer: optim.Optimizer):
        """Setup SWA scheduler."""
        self.swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=self.swa_lr)
        
    def update(self, epoch: int, total_epochs: int):
        """Update SWA model if in SWA phase."""
        if epoch >= int(total_epochs * self.swa_start):
            self.swa_model.update_parameters(self.model)
            if self.swa_scheduler:
                self.swa_scheduler.step()
            return True
        return False
    
    def finalize(self, data_loader=None):
        """Finalize SWA by updating batch norm statistics."""
        if data_loader is not None:
            # Update batch norm statistics using training data
            torch.optim.swa_utils.update_bn(data_loader, self.swa_model)
        else:
            # Log warning if no data loader provided
            import logging
            logger = logging.getLogger(__name__)
            logger.warning("SWA finalize called without data_loader - batch norm statistics not updated")
    
    def get_swa_model(self):
        """Get the SWA averaged model."""
        return self.swa_model


def fixed_finalize_training_with_swa(self, train_loader=None) -> Optional[nn.Module]:
    """Fixed training finalization with proper SWA BN update."""
    if self.swa:
        # Finalize with data loader to update BN stats
        self.swa.finalize(data_loader=train_loader)
        return self.swa.get_swa_model()
    return None