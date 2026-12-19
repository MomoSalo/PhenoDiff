import math

import torch
import torch.nn as nn
import torch.nn.functional as F



class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()

        if dim < 4 or dim % 2 != 0:
            raise ValueError("dim must be even and >= 4")

        half = dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half).float()
            / (half - 1)
        )

        self.register_buffer(
            "frequencies",
            frequencies
        )

    def forward(self, t):

        angles = (
            t.float().unsqueeze(1)
            * self.frequencies.unsqueeze(0)
        )

        return torch.cat([
            angles.sin(),
            angles.cos()
        ], dim=-1)


class ResidualBlock(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):

        return x + self.network(x)


class NoisePredictor(nn.Module):

    def __init__(
        self,
        latent_dim=64,
        hidden_dim=256,
        time_dim=64,
        num_blocks=3
    ):
        super().__init__()

        self.latent_dim = latent_dim

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.input_layer = nn.Linear(
            latent_dim + time_dim,
            hidden_dim
        )

        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim)
            for _ in range(num_blocks)
        ])

        self.output_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, z_t, t):

        t_embedding = self.time_embedding(t)

        x = torch.cat(
            [z_t, t_embedding],
            dim=-1
        )

        x = self.input_layer(x)
        x = self.blocks(x)

        return self.output_layer(x)


class GaussianDiffusion(nn.Module):

    def __init__(
        self,
        model,
        timesteps=200,
        beta_start=0.0005,
        beta_end=0.1,
        residual_prediction=False
    ):
        super().__init__()
        
        self.residual_prediction = residual_prediction

        self.model = model
        self.timesteps = timesteps

        betas = torch.linspace(
            beta_start,
            beta_end,
            timesteps
        )

        alphas = 1.0 - betas

        alpha_bars = torch.cumprod(
            alphas,
            dim=0
        )

        alpha_bars_prev = torch.cat([
            torch.ones(1),
            alpha_bars[:-1]
        ])

        posterior_variance = (
            betas
            * (1.0 - alpha_bars_prev)
            / (1.0 - alpha_bars)
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

        self.register_buffer(
            "posterior_variance",
            posterior_variance
        )

    @staticmethod
    def extract(values, t):

        return values[t].unsqueeze(-1)

    def q_sample(self, z_0, t, noise=None):

        if noise is None:
            noise = torch.randn_like(z_0)

        alpha_bar = self.extract(
            self.alpha_bars, t
        )

        z_t = (
            alpha_bar.sqrt() * z_0
            + (1.0 - alpha_bar).sqrt() * noise
        )

        return z_t

    def training_loss(
        self,
        z_0,
        t=None,
        noise=None
    ):

        if t is None:
            t = torch.randint(
                0,
                self.timesteps,
                (z_0.size(0),),
                device=z_0.device
            )

        if noise is None:
            noise = torch.randn_like(z_0)

        z_t = self.q_sample(
            z_0, t, noise
        )

        predicted_noise = self.predict_noise(z_t, t)

        return F.mse_loss(
            predicted_noise,
            noise
        )
        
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

    @torch.no_grad()
    def p_sample(self, z_t, t):

        beta = self.extract(self.betas, t)
        alpha = self.extract(self.alphas, t)

        alpha_bar = self.extract(
            self.alpha_bars, t
        )

        predicted_noise = self.predict_noise(z_t, t)

        mean = (
            z_t
            - beta
            / (1.0 - alpha_bar).sqrt()
            * predicted_noise
        ) / alpha.sqrt()

        variance = self.extract(
            self.posterior_variance, t
        )

        noise = torch.randn_like(z_t)

        mask = (t > 0).float().unsqueeze(-1)

        return (
            mean
            + mask * variance.sqrt() * noise
        )

    @torch.no_grad()
    def sample(self, n_samples):

        device = self.betas.device

        z = torch.randn(
            n_samples,
            self.model.latent_dim,
            device=device
        )

        for step in reversed(
            range(self.timesteps)
        ):

            t = torch.full(
                (n_samples,),
                step,
                device=device,
                dtype=torch.long
            )

            z = self.p_sample(z, t)

        return z
    
    def predict_noise(self, z_t, t):

        prediction = self.model(z_t, t)

        if not self.residual_prediction:
            return prediction

        alpha_bar = self.extract(
            self.alpha_bars, t
        )

        gaussian_prediction = (
            (1.0 - alpha_bar).sqrt() * z_t
        )

        residual = (
            alpha_bar.sqrt() * prediction
        )

        return gaussian_prediction + residual