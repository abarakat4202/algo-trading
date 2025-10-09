"""
Fix for OneCycleLR scheduler step timing issue

ISSUE: OneCycleLR expects step() to be called after EACH BATCH, not each epoch
SOLUTION: Update scheduler stepping logic based on scheduler type
"""

def fixed_train_epoch_with_proper_scheduler_stepping(self, model, train_loader, optimizer, 
                                                     criterion, scheduler, epoch, use_amp, scaler):
    """Fixed training epoch with correct scheduler stepping."""
    total_loss = 0.0
    num_batches = 0
    
    # Check if scheduler needs per-batch stepping
    is_one_cycle = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    
    # Get gradient accumulation steps
    accumulation_steps = self.config['training'].get('gradient_accumulation_steps', 1)
    gradient_clip_norm = self.config['training'].get('gradient_clip_norm', 1.0)
    
    # Progress bar for batches
    pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}", leave=False)
    
    for batch_idx, (X, y_direction, y_ohlc, y_volatility) in enumerate(pbar):
        X = X.to(self.device, non_blocking=True)
        y_direction = y_direction.to(self.device, non_blocking=True)
        y_ohlc = y_ohlc.to(self.device, non_blocking=True)
        y_volatility = y_volatility.to(self.device, non_blocking=True)
        
        # Apply curriculum learning and data augmentation
        X, y_direction, y_ohlc, y_volatility = self.training_manager.prepare_batch(
            X, y_direction, y_ohlc, y_volatility, epoch, training=True
        )
        
        # Mixed precision forward pass
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            predictions = model(X)
            
            # Update epoch for adaptive loss behavior
            if hasattr(criterion, 'update_epoch'):
                criterion.update_epoch(epoch)
            
            # Compute loss
            loss_dict = criterion(predictions, y_direction, y_ohlc, y_volatility)
            loss = loss_dict['total']
            
            # Scale loss for gradient accumulation
            loss = loss / accumulation_steps
        
        # Backward pass with AMP
        scaler.scale(loss).backward()
        
        # Update weights every accumulation_steps batches
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            
            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
            # Step OneCycleLR after each optimizer step
            if is_one_cycle:
                scheduler.step()
        
        total_loss += loss.item() * accumulation_steps
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'Loss': f"{loss.item() * accumulation_steps:.4f}"})
    
    return {'loss': total_loss / num_batches}


def fixed_scheduler_setup(self, optimizer, total_epochs, steps_per_epoch=None):
    """Fixed scheduler setup with proper steps_per_epoch for OneCycleLR."""
    training_config = self.config.get('training', {})
    scheduler_type = training_config.get('scheduler', 'CosineAnnealingWarmRestarts')
    scheduler_config = training_config.get('schedulers', {}).get(scheduler_type, {})
    
    if scheduler_type == 'OneCycleLR':
        # OneCycleLR needs to know total steps
        if steps_per_epoch is None:
            # This should be provided by the training loop
            raise ValueError("OneCycleLR requires steps_per_epoch to be specified")
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]['lr'],
            total_steps=total_epochs * steps_per_epoch,
            epochs=total_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=scheduler_config.get('pct_start', 0.1),
            anneal_strategy='cos',
            div_factor=25.0,
            final_div_factor=10000.0
        )
    elif scheduler_type == 'CosineAnnealingWarmRestarts':
        # ... existing code ...
        pass
    # ... rest of scheduler types ...
    
    return scheduler