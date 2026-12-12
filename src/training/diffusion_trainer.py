import torch

from tqdm import tqdm


def sample_posterior(mu, logvar):

    std = torch.exp(0.5 * logvar)

    return mu + std * torch.randn_like(std)


def train_epoch(
    diffusion,
    loader,
    optimizer,
    mean,
    std,
    device,
    gradient_clip=1.0
):

    diffusion.train()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Training DDPM",
        leave=False
    )

    for mu, logvar in progress:

        mu = mu.to(device)
        logvar = logvar.to(device)

        # Sample from the frozen VAE posterior
        z = sample_posterior(mu, logvar)

        # Normalize the clean latent vectors
        z_0 = (z - mean) / std

        optimizer.zero_grad(set_to_none=True)

        loss = diffusion.training_loss(z_0)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            diffusion.parameters(),
            gradient_clip
        )

        optimizer.step()

        batch_size = z_0.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / total_samples


@torch.no_grad()
def validate_epoch(
    diffusion,
    loader,
    device
):

    diffusion.eval()

    total_loss = 0.0
    total_samples = 0

    for z_0, t, noise in loader:

        z_0 = z_0.to(device)
        t = t.to(device)
        noise = noise.to(device)

        loss = diffusion.training_loss(
            z_0,
            t=t,
            noise=noise
        )

        batch_size = z_0.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples