import torch
from .divergence import kl_divergence_loss
import time
import sys

def train_model(model, data, num_clusters, lr=1e-3, epochs=1000, device=None):
    """
    Training function for the GCN-Transformer model
    
    Parameters:
        model: Model instance to train
        data: PyG format data
        num_clusters: Number of clusters
        lr: Learning rate
        epochs: Number of training epochs
        device: Computing device
        
    Returns:
        The trained model
    """
    if device is None:
        device = next(model.parameters()).device
        
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Progress bar variables
    start_time = time.time()
    bar_length = 10  # Length of progress bar
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Forward pass to get node representations
        x = model(data)
        
        # Calculate clustering soft assignment
        q = 1.0 / (1.0 + torch.sum((x.unsqueeze(1) - model.cluster_layer) ** 2, dim=2))
        q = q / q.sum(dim=1, keepdim=True)
        
        # Calculate target distribution
        p = model.target_distribution(q)

        # Calculate loss
        loss = kl_divergence_loss(q, p)
        
        # Backpropagation and optimization
        loss.backward()
        optimizer.step()

        # Update real-time progress bar
        progress = (epoch + 1) / epochs
        block = int(round(bar_length * progress))
        elapsed_time = time.time() - start_time
        
        # Estimate remaining time - simplified to only show seconds
        if epoch > 0:
            time_per_epoch = elapsed_time / (epoch + 1)
            eta = time_per_epoch * (epochs - epoch - 1)
            eta_str = f"{int(eta)}s"
        else:
            eta_str = ""
        
        # Scientific notation for loss
        loss_str = f"{loss.item():.5e}"
        
        # Build progress bar string
        progress_bar = "█" * block + "░" * (bar_length - block)
        
        # Clear current line and print new progress info
        sys.stdout.write(f"\rSpaFormer Training: |{progress_bar}|[{epoch+1}/{epochs}] Loss: {loss_str} ETA: {eta_str}")
        sys.stdout.flush()
    
    # Add newline and display summary after completion
    total_time = time.time() - start_time
    time_str = f"{int(total_time)}s"
        
    print(f"\nTraining completed in {time_str}")
            
    return model