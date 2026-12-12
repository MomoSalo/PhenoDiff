from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt

from scripts.evaluate_diffusion import load_diffusion


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"

N_SAMPLES = 2000
N_PROJECTIONS = 256


@torch.no_grad()
def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    diffusion, mean, std = load_diffusion(device)

    data = torch.load(
        DATA_DIR / "latents.pt",
        map_location="cpu",
        weights_only=True
    )

    # Training posterior parameters
    train_mu = data["train"]["mu"]
    train_logvar = data["train"]["logvar"]

    # Covariance in normalized latent space
    normalized_mu = (
        train_mu - mean.cpu()
    ) / std.cpu()

    centered = normalized_mu - normalized_mu.mean(0)

    covariance = (
        centered.T @ centered / len(train_mu)
        + torch.diag(
            train_logvar.exp().mean(0)
            / std.cpu().square()
        )
    ).to(device)

    dim = covariance.size(0)

    identity = torch.eye(dim, device=device)

    # Sample validation posterior
    indices = torch.randperm(
        len(data["val"]["mu"])
    )[:N_SAMPLES]

    mu = data["val"]["mu"][indices].to(device)

    logvar = data["val"]["logvar"][indices].to(device)

    z = mu + torch.exp(
        0.5 * logvar
    ) * torch.randn_like(mu)

    z_0 = (z - mean) / std

    # ----------------------------------
    # Experiment 1: Denoising performance
    # ----------------------------------

    timesteps = [0, 9, 24, 49, 99, 149, 199]

    records = []

    for step in timesteps:

        t = torch.full(
            (len(z_0),),
            step,
            dtype=torch.long,
            device=device
        )

        noise = torch.randn_like(z_0)

        z_t = diffusion.q_sample(z_0, t, noise)

        alpha_bar = diffusion.alpha_bars[step]

        # DDPM prediction
        ddpm_noise = diffusion.predict_noise(z_t, t)

        # Standard Gaussian prediction
        gaussian_noise = (
            (1 - alpha_bar).sqrt() * z_t
        )

        # Fitted Gaussian prediction
        noisy_covariance = (
            alpha_bar * covariance
            + (1 - alpha_bar) * identity
        )

        fitted_noise = (
            (1 - alpha_bar).sqrt()
            * torch.linalg.solve(
                noisy_covariance,
                z_t.T
            ).T
        )

        records.append({
            "timestep": step + 1,

            "ddpm_mse": F.mse_loss(
                ddpm_noise, noise
            ).item(),

            "gaussian_mse": F.mse_loss(
                gaussian_noise, noise
            ).item(),

            "fitted_gaussian_mse": F.mse_loss(
                fitted_noise, noise
            ).item()
        })

    df = pd.DataFrame(records)

    print("\nDenoising performance:")
    print(df.to_string(index=False))

    df.to_csv(
        RESULTS_DIR / "denoising_diagnostics.csv",
        index=False
    )

    plt.figure(figsize=(10, 5))

    for column in [
        "ddpm_mse",
        "gaussian_mse",
        "fitted_gaussian_mse"
    ]:

        plt.plot(
            df["timestep"],
            df[column],
            marker="o",
            label=column
        )

    plt.xlabel("Diffusion timestep")
    plt.ylabel("Noise prediction MSE")
    plt.title("Denoising Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "denoising_diagnostics.png",
        dpi=200
    )

    plt.show()

    # ----------------------------------
    # Experiment 2: Latent distributions
    # ----------------------------------

    ddpm_z = torch.cat([
        diffusion.sample(min(128, len(z_0) - i))
        for i in range(0, len(z_0), 128)
    ])

    standard_z = (
        torch.randn_like(z_0) - mean
    ) / std

    L = torch.linalg.cholesky(
        covariance + 1e-6 * identity
    )

    fitted_z = torch.randn_like(z_0) @ L.T

    # Empirical training posterior
    idx = torch.randint(
        0, len(train_mu), (len(z_0),)
    )

    empirical_mu = train_mu[idx].to(device)

    empirical_logvar = train_logvar[idx].to(device)

    empirical_z = empirical_mu + torch.exp(
        0.5 * empirical_logvar
    ) * torch.randn_like(empirical_mu)

    empirical_z = (empirical_z - mean) / std

    # Random unit projection directions
    directions = torch.randn(
        dim, N_PROJECTIONS,
        device=device
    )

    directions = F.normalize(
        directions, dim=0
    )

    reference = (z_0 @ directions).sort(dim=0).values

    methods = {
        "standard_gaussian": standard_z,
        "fitted_gaussian": fitted_z,
        "empirical_posterior": empirical_z,
        "ddpm": ddpm_z
    }

    print("\nLatent sliced Wasserstein distances:")

    for name, samples in methods.items():

        projected = (
            samples @ directions
        ).sort(dim=0).values

        distance = (
            reference - projected
        ).abs().mean().item()

        print(f"{name}: {distance:.6f}")


if __name__ == "__main__":
    main()