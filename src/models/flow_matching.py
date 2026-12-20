import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.diffusion import NoisePredictor


class VelocityPredictor(NoisePredictor):

    def forward(self, z_t, t):

        # Scale continuous time for sinusoidal embeddings
        return super().forward(z_t, t * 200.0)


class FlowMatching(nn.Module):

    def __init__(self, model):

        super().__init__()

        self.model = model

    def forward(self, z_t, t):

        return self.model(z_t, t)

    def training_loss(self, z_data, t=None, noise=None):

        batch_size = z_data.shape[0]
        device = z_data.device

        # Sample Gaussian noise
        if noise is None:

            noise = torch.randn_like(z_data)

        # Sample continuous time
        if t is None:

            t = torch.rand(batch_size, device=device)

        t_expanded = t.unsqueeze(-1)

        # Linear interpolation
        z_t = (
            (1.0 - t_expanded) * noise
            + t_expanded * z_data
        )

        # Target velocity
        target_velocity = z_data - noise

        # Predicted velocity
        predicted_velocity = self.model(z_t, t)

        # Flow Matching loss
        loss = F.mse_loss(
            predicted_velocity,
            target_velocity
        )

        return loss

    @torch.no_grad()
    def sample(self, n_samples, num_steps=100):

        if num_steps < 1:
            raise ValueError("num_steps must be positive")

        device = next(self.parameters()).device

        # Initial Gaussian noise
        z = torch.randn(
            n_samples,
            self.model.latent_dim,
            device=device
        )

        dt = 1.0 / num_steps

        # Solve the ODE using Heun's method
        for step in range(num_steps):

            t = torch.full(
                (n_samples,),
                step * dt,
                device=device
            )

            # First velocity evaluation
            k1 = self.model(z, t)

            # Euler prediction
            z_euler = z + dt * k1

            # Second velocity evaluation
            k2 = self.model(z_euler, t + dt)

            # Heun correction
            z = z + 0.5 * dt * (k1 + k2)

        return z