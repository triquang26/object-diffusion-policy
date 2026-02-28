import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
import tqdm

# Set random seeds
torch.manual_seed(42)

sys.path.append(os.path.join(os.path.dirname(__file__), 'diffusion_policy'))
from diffusion_policy.dataset.pusht_image_dataset import PushTImageDataset
from mvp_model import VJEPADiffusionPolicy

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Hyperparams
    batch_size = 64
    num_epochs = 1 # Quick dry run
    action_dim = 2
    # The PushT observation horizon is usually 2 frames history. The action horizon generated is 16
    chunk_size = 16
    horizon = chunk_size
    n_obs_steps = 2
    
    # 2. Init Dataset & DataLoader
    print("Setting up PushT Real Dataset from zarr...")
    dataset_path = os.path.join(os.path.dirname(__file__), 'data', 'pusht', 'pusht_cchi_v7_replay.zarr')
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Cannot find dataset at {dataset_path}. Did you run the download script?")
        
    # Horizon 16, pad_before 1 (since n_obs_steps=2, we need 1 step of padding at the start of episode)
    # pad_after 15 (since chunk_size=16, we pad 15 steps at the end)
    dataset = PushTImageDataset(
        zarr_path=dataset_path,
        horizon=horizon,
        pad_before=n_obs_steps - 1,
        pad_after=horizon - 1 
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    # Create the normalizer to scale actions from/to [-1, 1]
    normalizer = dataset.get_normalizer()
    normalizer.to(device)
    print("Dataset normalizer loaded and moved to device")
    
    # 3. Init Model 
    # Let's use vit_large for faster training in this MVP. 
    model = VJEPADiffusionPolicy(action_dim=action_dim, vjepa_version="vit_large").to(device)
    
    # 4. Optimizer and Noise Scheduler
    # We only train Diffusion UNet & MLP Projector (V-JEPA is frozen)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-4, 
        weight_decay=1e-6
    )
    
    # Standard DDPM Scheduler for training Diffusion Process (using 100 timesteps like DP)
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule='squaredcos_cap_v2', 
        clip_sample=True,
        prediction_type='epsilon'
    )
    
    # Create directory for checkpoints
    ckpt_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Training Loop
    print(f"Starting Training Loop for {num_epochs} Epochs...")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        
        # Use TQDM to track batches 
        pbar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, batch in enumerate(pbar):
            # The dictionary has 'obs' and 'action'
            # batch['obs']['image'] is shape [B, horizon, 3, 96, 96]
            images_full = batch['obs']['image'].to(device) 
            images = images_full[:, :n_obs_steps, ...] # shape: [B, 2, 3, 96, 96]
            
            # Action is shape [B, horizon, action_dim] -> [B, 16, 2]
            gt_actions_unnorm = batch['action'].to(device)
            
            # NORMALIZE the ground truth actions before adding noise
            gt_actions = normalizer['action'].normalize(gt_actions_unnorm)
            
            # Sample random noise with same shape as actions
            noise = torch.randn_like(gt_actions, device=device)
            
            # Sample random timesteps for each sample in batch
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, 
                (images.shape[0],), device=device
            ).long()
            
            # Add noise to normalized ground truth actions
            noisy_actions = noise_scheduler.add_noise(gt_actions, noise, timesteps)
            
            # Predict noise (Vision Encoder + U-Net)
            noise_pred = model(images, noisy_actions, timesteps)
            
            # Loss is MSE between predicted noise and actual added noise
            loss = nn.functional.mse_loss(noise_pred, noise)
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix(mse=f"{loss.item():.4f}")
            
            # Limit to 5 steps per epoch for quick dry-run
            if batch_idx >= 4:
                break
                
        avg_loss = epoch_loss / len(dataloader)
        print(f"--> Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint unconditionally for dry-run
        ckpt_path = os.path.join(ckpt_dir, f"vjepa_dp_pusht_epoch_{epoch+1}.pt")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'normalizer_state_dict': normalizer.state_dict(),
            'epoch': epoch + 1,
            'loss': avg_loss
        }, ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")
            
    print("🎉 Training Completed on Real PushT Dataset!")

if __name__ == "__main__":
    train()
