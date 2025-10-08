from torch.optim.lr_scheduler import _LRScheduler
import math

class CosineAnnealingWarmRestarts(_LRScheduler):
    """Enhanced Cosine Annealing with Warm Restarts and learning rate finder."""
    
    def __init__(self, optimizer, T_0: int, T_mult: int = 1, eta_min: float = 0, 
                 warmup_epochs: int = 5, last_epoch: int = -1):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        self.T_cur = 0
        self.T_i = T_0
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Warmup phase
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs 
                    for base_lr in self.base_lrs]
        
        # Cosine annealing phase
        adjusted_epoch = self.last_epoch - self.warmup_epochs
        
        if adjusted_epoch == 0:
            return self.base_lrs
        elif (adjusted_epoch - 1 - self.T_i) % (2 * self.T_i) == 0:
            return [group['lr'] + (base_lr - self.eta_min) * 
                    (1 - math.cos(math.pi / self.T_i)) / 2
                    for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)]
        
        return [(1 + math.cos(math.pi * self.T_cur / self.T_i)) / 
                (1 + math.cos(math.pi * (self.T_cur - 1) / self.T_i)) *
                (group['lr'] - self.eta_min) + self.eta_min
                for group in self.optimizer.param_groups]
    
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = 0
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch >= self.warmup_epochs:
                adjusted_epoch = epoch - self.warmup_epochs
                if adjusted_epoch >= self.T_i:
                    self.T_cur = adjusted_epoch % self.T_i
                else:
                    self.T_cur = adjusted_epoch
            else:
                self.T_cur = 0
        
        self.last_epoch = epoch
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr
