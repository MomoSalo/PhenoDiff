from pathlib import Path

import yaml
import torch
import pandas as pd

from torch.utils.data import DataLoader, TensorDataset

from src.models.diffusion import (
    NoisePredictor,
    GaussianDiffusion
)

from src.training.diffusion_trainer import (
    train_epoch,
    validate_epoch
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def main():

    with open(ROOT / "configs/diffusion.yaml") as file:
        config = yaml.safe_load(file)

    train_config = config["training"]

    torch.manual_seed(config["seed"])

    torch.set_num_threads(
        train_config["num_threads"]
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    CHECKPOINT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Load cached VAE posteriors
    data = torch.load(
        DATA_DIR / "latents.pt",
        map_location="cpu",
        weights_only=True
    )

    mean = data["mean"].to(device)
    std = data["std"].to(device)

    train_dataset = TensorDataset(
        data["train"]["mu"],
        data["train"]["logvar"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True
    )

    # Construct fixed validation samples
    generator = torch.Generator()
    generator.manual_seed(1234)

    val_mu = data["val"]["mu"]
    val_logvar = data["val"]["logvar"]

    val_z = val_mu + torch.exp(
        0.5 * val_logvar
    ) * torch.randn(
        val_mu.shape,
        generator=generator
    )

    val_z = (
        val_z - data["mean"]
    ) / data["std"]

    val_t = torch.randint(
        0,
        config["diffusion"]["timesteps"],
        (len(val_z),),
        generator=generator
    )

    val_noise = torch.randn(
        val_z.shape,
        generator=generator
    )

    val_dataset = TensorDataset(
        val_z,
        val_t,
        val_noise
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False
    )

    # Initialize the diffusion model
    model = NoisePredictor(
        **config["model"]
    )

    diffusion = GaussianDiffusion(
        model=model,
        **config["diffusion"]
    ).to(device)

    optimizer = torch.optim.AdamW(
        diffusion.parameters(),
        lr=train_config["learning_rate"]
    )

    num_parameters = sum(
        p.numel()
        for p in diffusion.parameters()
        if p.requires_grad
    )

    print("Training molecules:", len(train_dataset))
    print("Validation molecules:", len(val_dataset))
    print("Trainable parameters:", num_parameters)

    print(
        "Final alpha_bar:",
        diffusion.alpha_bars[-1].item()
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(
        1, train_config["epochs"] + 1
    ):

        train_loss = train_epoch(
            diffusion=diffusion,
            loader=train_loader,
            optimizer=optimizer,
            mean=mean,
            std=std,
            device=device,
            gradient_clip=train_config["gradient_clip"]
        )

        val_loss = validate_epoch(
            diffusion=diffusion,
            loader=val_loader,
            device=device
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train MSE: {train_loss:.5f} | "
            f"Val MSE: {val_loss:.5f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "diffusion_history.csv",
            index=False
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "epoch": epoch,
                "model_state_dict": diffusion.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "mean": mean.cpu(),
                "std": std.cpu(),
                "val_loss": val_loss
            }, CHECKPOINT_DIR / "diffusion_best.pt")

            print("Best diffusion model saved.")

    print("\nTraining completed!")


if __name__ == "__main__":
    main()