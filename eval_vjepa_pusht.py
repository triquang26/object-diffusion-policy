import sys
import os
import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

sys.path.append(os.path.join(os.path.dirname(__file__), 'diffusion_policy'))
from diffusion_policy.env_runner.pusht_image_runner import PushTImageRunner
from diffusion_policy.model.common.normalizer import LinearNormalizer
from mvp_model import VJEPADiffusionPolicy
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

class VJEPAPolicyAdapter(BaseImagePolicy):
    """
    Adapter bridging VJEPADiffusionPolicy to BaseImagePolicy interface.
    This allows `PushTImageRunner` to simulate and record rollout videos easily.
    """
    def __init__(self, model, normalizer, noise_scheduler, num_inference_steps=100, device='cuda'):
        super().__init__()
        self.model = model
        self.normalizer = normalizer
        self.noise_scheduler = noise_scheduler
        self.num_inference_steps = num_inference_steps
        self.n_action_steps = 8 # Predict 8 actions per step out of the 16
        self.n_obs_steps = 2
        
        # Move components to device
        self.model.to(device).eval()
        self.normalizer.to(device)
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        
    def reset(self):
        pass

    def predict_action(self, obs_dict):
        """
        obs_dict: must include "image" key
        result: must include "action" key
        """
        # Get the device from the model
        model_device = next(self.model.parameters()).device
        
        # obs_dict['image'] is shape [B, To, 3, 96, 96]
        images = obs_dict['image'].to(model_device)
        B = images.shape[0]
        
        # Ensure we only use the specified number of observation steps (history)
        images = images[:, -self.n_obs_steps:, ...] 

        # We need to initialize random noise for the action chunk
        # Action shape: [B, 16, 2]
        noisy_action = torch.randn(
            (B, 16, 2), device=model_device
        )
        
        # Reverse diffusion process (denoising)
        for t in self.noise_scheduler.timesteps:
            # Predict noise residual
            # Expand timestep to match batch size
            timesteps = t.expand(B).to(model_device)
            
            with torch.no_grad():
                noise_pred = self.model(images, noisy_action, timesteps)
            
            # Compute previous noisy sample x_t -> x_{t-1}
            noisy_action = self.noise_scheduler.step(
                model_output=noise_pred, 
                timestep=t, 
                sample=noisy_action
            ).prev_sample
            
        # The denoised action chunk
        action_pred = noisy_action 
        
        # Unnormalize to original scale
        action_pred_unnorm = self.normalizer['action'].unnormalize(action_pred)
        
        # In Receding Horizon Control (Diffusion Policy), we extract `n_action_steps`
        # starting right after the observation horizon ends.
        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        
        # Action chunk to execute
        action = action_pred_unnorm[:, start:end]
        
        return {
            'action': action,
            'action_pred': action_pred_unnorm
        }

def evaluate():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--checkpoint', '-c', required=True, help='Path to .pt checkpoint file')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Evaluating V-JEPA MVP on device: {device}")
    
    # 1. Load model and normalizer
    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    model = VJEPADiffusionPolicy(action_dim=2, vjepa_version="vit_large")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    normalizer = LinearNormalizer()
    normalizer.load_state_dict(checkpoint['normalizer_state_dict'])
    
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule='squaredcos_cap_v2', 
        clip_sample=True,
        prediction_type='epsilon'
    )
    
    # Create the Policy wrapper
    policy = VJEPAPolicyAdapter(
        model=model, 
        normalizer=normalizer, 
        noise_scheduler=noise_scheduler,
        device=device
    )
    
    # 2. Setup Evaluation Runner
    # The runner automatically connects to PushT simulation and produces MP4 visualizations
    output_dir = os.path.join(os.path.dirname(__file__), 'pusht_eval_output')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Evaluating in Simulation. Output will be saved to: {output_dir}/media/")
    runner = PushTImageRunner(
        output_dir=output_dir,
        n_train=0, # No need to run train conditions
        n_test=5,  # Run 5 episodes to evaluate
        n_test_vis=5, # Save MP4s for all 5 episodes
        max_steps=30,
        n_obs_steps=2,
        n_action_steps=8,
        fps=10,
        render_size=96
    )
    
    # Run simulation
    logs = runner.run(policy)
    
    print("====================")
    print("EVALUATION RESULTS")
    print("====================")
    for key, val in logs.items():
        if isinstance(val, (int, float)):
            print(f"{key}: {val:.3f}")
            
    print("Videos generation complete. Please check the `pusht_eval_output/media` folder.")
    
if __name__ == "__main__":
    evaluate()
