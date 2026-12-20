from pathlib import Path

import torch
import yaml
import pandas as pd

from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from src.models.flow_matching import VelocityPredictor, FlowMatching


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def sample_posterior(mu, logvar):

    std = torch.exp(0.5 * logvar)

    return mu + std * torch.randn_like(mu)


def main():

    # Load configuration
    with open(ROOT / "configs/flow_matching.yaml") as f:
        config = yaml.safe_load(f)

    cfg = config["training"]

    torch.manual_seed(config["seed"])
    torch.set_num_threads(cfg["num_threads"])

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

    # Load VAE latent distributions
    data = torch.load(
        DATA_DIR / "latents.pt",
        map_location="cpu",
        weights_only=True
    )

    mean = data["mean"].to(device)
    std = data["std"].to(device).clamp_min(1e-6)

    # Training dataset
    train_dataset = TensorDataset(
        data["train"]["mu"],
        data["train"]["logvar"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True
    )

    # Fixed validation samples
    val_mu = data["val"]["mu"].to(device)
    val_logvar = data["val"]["logvar"].to(device)

    val_z = sample_posterior(val_mu, val_logvar)
    val_z = (val_z - mean) / std

    val_noise = torch.randn_like(val_z)

    val_t = torch.rand(
        len(val_z),
        device=device
    )

    # Initialize Flow Matching
    predictor = VelocityPredictor(
        **config["model"]
    )

    model = FlowMatching(predictor).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"]
    )

    print("Training molecules:", len(train_dataset))
    print("Validation molecules:", len(val_z))

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, cfg["epochs"] + 1):

        # ==========================
        # Training
        # ==========================

        model.train()

        total_loss = 0.0
        total_samples = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}",
            leave=False
        )

        for mu, logvar in progress:

            mu = mu.to(device)
            logvar = logvar.to(device)

            # Sample molecular latent vectors
            z = sample_posterior(mu, logvar)

            # Normalize latent vectors
            z = (z - mean) / std

            optimizer.zero_grad(set_to_none=True)

            # Flow Matching loss
            loss = model.training_loss(z)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg["gradient_clip"]
            )

            optimizer.step()

            total_loss += loss.item() * len(z)
            total_samples += len(z)

            progress.set_postfix(
                loss=f"{loss.item():.5f}"
            )

        train_loss = total_loss / total_samples

        # ==========================
        # Validation
        # ==========================

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for i in range(
                0, len(val_z), cfg["batch_size"]
            ):

                j = i + cfg["batch_size"]

                loss = model.training_loss(
                    val_z[i:j],
                    t=val_t[i:j],
                    noise=val_noise[i:j]
                )

                val_loss += (
                    loss.item() * len(val_z[i:j])
                )

        val_loss /= len(val_z)

        print(
            f"Epoch {epoch:02d} | "
            f"Train MSE: {train_loss:.6f} | "
            f"Val MSE: {val_loss:.6f}"
        )

        # Save training history
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "flow_matching_history.csv",
            index=False
        )

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "mean": mean.cpu(),
                "std": std.cpu(),
                "val_loss": val_loss
            }, CHECKPOINT_DIR / "flow_matching_best.pt")

            print("Best model saved.")

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()