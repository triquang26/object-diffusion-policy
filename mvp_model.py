import sys
import os

# Add paths to enable importing from the repos
sys.path.append(os.path.join(os.path.dirname(__file__), 'diffusion_policy'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'vjepa2'))

import torch
import torch.nn as nn
import logging

from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
# You can also use other diffusion implementations from diffusion_policy if needed
from vjepa2.src.hub.backbones import vjepa2_vit_large, vjepa2_vit_huge, vjepa2_vit_giant

logger = logging.getLogger(__name__)

class VJEPADiffusionPolicy(nn.Module):
    def __init__(self, 
                 action_dim: int, 
                 vjepa_version: str = "vit_large", 
                 action_chunk_size: int = 16,
                 diffusion_step_embed_dim: int = 256):
        super().__init__()
        
        # 1. INIT VISION ENCODER (V-JEPA 2)
        print(f"Loading V-JEPA 2 ({vjepa_version}) as Vision Encoder...")
        if vjepa_version == "vit_large":
            # Returns a tuple (encoder, predictor). We just want the encoder.
            self.vision_encoder, _ = vjepa2_vit_large(pretrained=True)
            vjepa_latent_dim = self.vision_encoder.embed_dim # Usually 1024 for ViT-L
        elif vjepa_version == "vit_huge":
            self.vision_encoder, _ = vjepa2_vit_huge(pretrained=True)
            vjepa_latent_dim = self.vision_encoder.embed_dim # Usually 1280 for ViT-H
        elif vjepa_version == "vit_giant":
            self.vision_encoder, _ = vjepa2_vit_giant(pretrained=True)
            vjepa_latent_dim = self.vision_encoder.embed_dim # Usually 1408 for ViT-g
        else:
            raise ValueError(f"Unknown V-JEPA version {vjepa_version}")

        # Freeze the weights of V-JEPA 
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
            
        print(f"V-JEPA 2 loaded. Embed dim: {vjepa_latent_dim}")

        # Add a small MLP Projector to compress VJEPA's latent 
        # (Helps U-Net map visual features more efficiently)
        projected_dim = 512
        self.vision_projector = nn.Sequential(
            nn.Linear(vjepa_latent_dim, projected_dim),
            nn.Mish(),
            nn.Linear(projected_dim, projected_dim)
        )
            
        # 2. INIT ACTION EXPERT (1D U-NET from Diffusion Policy)
        # Using the `global_cond_dim` to condition on the projected Unified Latent `z`
        self.noise_prediction_net = ConditionalUnet1D(
            input_dim=action_dim,              # Action dimension (e.g. 2 for x,y)
            global_cond_dim=projected_dim,     # Dimension of the Unified Latent z after projection
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=[256, 512, 1024],
            cond_predict_scale=True            # Enable FiLM (Feature-wise Linear Modulation)
        )
        
    def forward(self, image_sequence, noisy_actions, timesteps):
        """
        Input:
            - image_sequence: [Batch, Frames, C, H, W] (Visual history)
            - noisy_actions: [Batch, Chunk_Size, Action_Dim] (Noisy action chunk)
            - timesteps: [Batch,] (Current diffusion timestep k)
        Output:
            - noise_pred: [Batch, Chunk_Size, Action_Dim] (Predicted noise)
        """
        batch_size = image_sequence.shape[0]
        device = image_sequence.device
        
        # === A. VISION PIPELINE ===
        with torch.no_grad(): # Ensure gradient flow is off for V-JEPA
            # V-JEPA expects specific shape/inputs. 
            # Note: We must ensure it receives [Batch, C, Frames, H, W] if using 3D convolutions like tubelets
            # Let's permute the image_sequence if it's [B, F, C, H, W] to [B, C, F, H, W]
            imgs = image_sequence.permute(0, 2, 1, 3, 4)
            
            # V-JEPA outputs a latent representation. The forward method usually returns
            # all patch tokens. We need to pool them (e.g., mean pooling).
            # vjepa2 encoder returns [batch, num_patches, embed_dim]
            patches = self.vision_encoder(imgs) 
            z_raw = patches.mean(dim=1) # Simple mean pooling over all sequence & spatial tokens
            
        # Project z_raw to a global condition vector
        global_cond = self.vision_projector(z_raw) # Shape: [Batch, projected_dim]
        
        # === B. DIFFUSION EXPERT PIPELINE ===
        # Feed `global_cond` into the U-Net along with the timestep for denoising
        noise_pred = self.noise_prediction_net(
            sample=noisy_actions, 
            timestep=timesteps, 
            global_cond=global_cond
        )
        
        return noise_pred

if __name__ == "__main__":
    print("Testing architecture pipeline (DRY-RUN)...")
    batch_size = 2
    chunk_size = 16
    action_dim = 2 # Assuming PushT (x, y)
    
    # Init model using ViT-Large to keep it manageable for test
    model = VJEPADiffusionPolicy(action_dim=action_dim, vjepa_version="vit_large")
    
    # Dummy data
    # V-JEPA works with [B, Frames, C, H, W] as we structured it above
    # frames = 2, C = 3, H = 256, W = 256
    dummy_images = torch.randn(batch_size, 2, 3, 256, 256) 
    dummy_noisy_actions = torch.randn(batch_size, chunk_size, action_dim)
    dummy_timesteps = torch.randint(0, 100, (batch_size,))
    
    print("Forward pass starting...")
    predicted_noise = model(dummy_images, dummy_noisy_actions, dummy_timesteps)
    
    print("Input actions shape:", dummy_noisy_actions.shape)
    print("Predicted noise shape:", predicted_noise.shape)
    assert dummy_noisy_actions.shape == predicted_noise.shape, "Shape mismatch error!"
    print("SUCCESS: Architecture pipeline connected perfectly!")
    
