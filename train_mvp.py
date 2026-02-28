import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'diffusion_policy'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'vjepa2'))

import torch
import torch.nn as nn
from mvp_model import VJEPADiffusionPolicy
from torch.utils.data import DataLoader, Dataset
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.optimization import get_scheduler

class MockPushTDataset(Dataset):
    """
    Mock dataset that generates random imagery and actions with the exact shape of PushT.
    This lets us isolate the architecture risk and make sure the Data Pipeline flows correctly.
    """
    def __init__(self, num_samples=100, frames=2, chunk_size=16, action_dim=2):
        self.num_samples = num_samples
        self.frames = frames
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        # PushT Image observations are (C, H, W). For V-JEPA we use frames.
        # Let's say we have 2 frames history. V-JEPA needs [C, Frames, H, W] inside the model
        # But we pass [Frames, C, H, W] from Dataset
        image = torch.randn(self.frames, 3, 256, 256)
        
        # Ground truth action chunk [16, 2] normalized to [-1, 1]
        action = torch.rand(self.chunk_size, self.action_dim) * 2 - 1.0
        
        return {
            'image': image,
            'action': action
        }

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Hyperparams
    batch_size = 4
    num_epochs = 5
    action_dim = 2
    chunk_size = 16
    
    # 2. Init Dataset & DataLoader
    print("Setting up Mock PushT DataLoader...")
    dataset = MockPushTDataset(num_samples=64, frames=2, chunk_size=chunk_size, action_dim=action_dim)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    
    # 3. Model
    # Here we use 'vit_large' which is the smallest model among giant, huge, large.
    model = VJEPADiffusionPolicy(action_dim=action_dim, vjepa_version="vit_large").to(device)
    
    # 4. Optimizer and Noise Scheduler
    # We only train Diffusion UNet & Projector (V-JEPA is frozen)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-4, 
        weight_decay=1e-6
    )
    
    # Standard DDPM Scheduler for training Diffusion Process
    # We configure 100 timesteps for the diffusion policy (faster training for MVP)
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule='squaredcos_cap_v2', # As used in Diffusion Policy
        clip_sample=True,
        prediction_type='epsilon'
    )
    
    # Training Loop
    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device)
            gt_actions = batch['action'].to(device)
            
            # Sample random noise with same shape as actions
            noise = torch.randn_like(gt_actions, device=device)
            
            # Sample random timesteps for each sample in batch
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, 
                (images.shape[0],), device=device
            ).long()
            
            # Add noise to ground truth actions (Forward Diffusion)
            noisy_actions = noise_scheduler.add_noise(gt_actions, noise, timesteps)
            
            # Predict noise (Backward Diffusion Expert)
            noise_pred = model(images, noisy_actions, timesteps)
            
            # Loss is MSE between predicted noise and actual added noise
            loss = nn.functional.mse_loss(noise_pred, noise)
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if batch_idx % 5 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch {batch_idx}: Denoising MSE Loss = {loss.item():.4f}")
                
        print(f"--> Epoch {epoch+1} Average Loss: {epoch_loss / len(dataloader):.4f}")
        
    print("🎉 MVP Training Dry-Run Completed Successfully!")
    
if __name__ == "__main__":
    train()
