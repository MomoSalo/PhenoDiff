from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from src.models.flow_matching import VelocityPredictor

from src.models.conditional_flow_matching import (
    ConditionalVelocityPredictor,
)


DATA_PATH = Path(
    "data/processed/lincs/conditional_dataset.pt"
)

PRETRAINED_PATH = Path(
    "checkpoints/flow_matching_best.pt"
)

SAVE_PATH = Path(
    "checkpoints/conditional_flow_matching_best.pt"
)

EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
SEED = 42


def make_loader(split, shuffle=False):

    dataset = TensorDataset(
        split["mu"].float(),
        split["logvar"].float(),
        split["condition"].float(),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )


def make_flow_batch(mu, logvar, mean, std, generator=None):

    # Sample from the VAE posterior
    epsilon = torch.randn(
        mu.shape,
        device=mu.device,
        generator=generator,
    )

    z_data = mu + torch.exp(0.5 * logvar) * epsilon

    # Normalize using MOSES latent statistics
    z_data = (z_data - mean) / std

    # Gaussian starting point
    z_noise = torch.randn(
        z_data.shape,
        device=z_data.device,
        generator=generator,
    )

    t = torch.rand(
        z_data.shape[0],
        device=z_data.device,
        generator=generator,
    )

    # Linear interpolation
    z_t = (
        (1 - t[:, None]) * z_noise
        + t[:, None] * z_data
    )

    target = z_data - z_noise

    return z_t, t, target


@torch.no_grad()
def validate(model, split, mean, std, device):

    model.eval()

    generator = torch.Generator(device=device)
    generator.manual_seed(123)

    mu = split["mu"].float()
    logvar = split["logvar"].float()
    condition = split["condition"].float()

    permutation = torch.randperm(
        len(condition),
        generator=torch.Generator().manual_seed(123),
    )

    shuffled = condition[permutation]

    loader = DataLoader(
        TensorDataset(
            mu,
            logvar,
            condition,
            shuffled,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    totals = {
        "conditional": 0.0,
        "unconditional": 0.0,
        "shuffled": 0.0,
    }

    n = 0

    for mu, logvar, condition, shuffled in loader:

        mu = mu.to(device)
        logvar = logvar.to(device)
        condition = condition.to(device)
        shuffled = shuffled.to(device)

        z_t, t, target = make_flow_batch(
            mu, logvar, mean, std, generator
        )

        predictions = {
            "conditional": model(z_t, t, condition),
            "unconditional": model.backbone(z_t, t),
            "shuffled": model(z_t, t, shuffled),
        }

        for name, prediction in predictions.items():

            loss = F.mse_loss(prediction, target)

            totals[name] += loss.item() * len(mu)

        n += len(mu)

    return {
        name: value / n
        for name, value in totals.items()
    }


def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False,
    )

    checkpoint = torch.load(
        PRETRAINED_PATH,
        map_location="cpu",
        weights_only=False,
    )

    backbone_config = checkpoint["config"]["model"]

    backbone = VelocityPredictor(**backbone_config)

    backbone_state = {
        key.removeprefix("model."): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith("model.")
    }

    backbone.load_state_dict(backbone_state)

    print(
        "Pretrained Flow Matching epoch:",
        checkpoint["epoch"],
    )

    mean = data["latent_mean"].float().to(device)
    std = data["latent_std"].float().to(device)

    input_dim = data["train"]["condition"].shape[1]
    latent_dim = data["train"]["mu"].shape[1]

    model = ConditionalVelocityPredictor(
        backbone=backbone,
        latent_dim=latent_dim,
        input_dim=input_dim,
        condition_dim=64,
    ).to(device)

    train_loader = make_loader(
        data["train"],
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    print("Training signatures:", len(data["train"]["mu"]))
    print("Validation signatures:", len(data["val"]["mu"]))
    print("Condition dimension:", input_dim)
    print("Latent dimension:", latent_dim)

    best_val_loss = float("inf")

    SAVE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        n = 0

        for mu, logvar, condition in train_loader:

            mu = mu.to(device)
            logvar = logvar.to(device)
            condition = condition.to(device)

            z_t, t, target = make_flow_batch(
                mu, logvar, mean, std
            )

            prediction = model(z_t, t, condition)

            loss = F.mse_loss(prediction, target)

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item() * len(mu)
            n += len(mu)

        train_loss = total_loss / n

        metrics = validate(
            model,
            data["val"],
            mean,
            std,
            device,
        )

        val_loss = metrics["conditional"]

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"Unconditional: {metrics['unconditional']:.4f} | "
            f"Shuffled: {metrics['shuffled']:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "backbone_config": backbone_config,
                    "latent_dim": latent_dim,
                    "input_dim": input_dim,
                    "condition_dim": 64,
                    "val_loss": val_loss,
                    "val_metrics": metrics,
                    "latent_mean": mean.cpu(),
                    "latent_std": std.cpu(),
                    "condition_mean": data["condition_mean"],
                    "condition_std": data["condition_std"],
                    "gene_ids": data["gene_ids"],
                },
                SAVE_PATH,
            )

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)
    print("Checkpoint:", SAVE_PATH)


if __name__ == "__main__":
    main()