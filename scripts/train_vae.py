from pathlib import Path

import yaml
import torch
import pandas as pd

from torch.utils.data import DataLoader

from src.models.vae import MolecularVAE
from src.training.vae_trainer import run_epoch
from src.preprocessing.dataset import MolecularDataset
from src.preprocessing.tokenizer import MolecularTokenizer


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def main():

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(ROOT / "configs/vae.yaml") as file:
        config = yaml.safe_load(file)

    torch.manual_seed(config["seed"])

    train_config = config["training"]

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Tokenizer
    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    # Datasets
    train_dataset = MolecularDataset(
        DATA_DIR / "train.npy"
    )

    val_dataset = MolecularDataset(
        DATA_DIR / "val.npy"
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False
    )

    # Model
    model_kwargs = {
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        **config["model"]
    }

    model = MolecularVAE(
        **model_kwargs
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"]
    )

    best_val_loss = float("inf")

    history = []

    for epoch in range(
        1,
        train_config["epochs"] + 1
    ):

        beta = train_config["beta_max"] * min(
            1.0,
            epoch / train_config["kl_warmup_epochs"]
        )

        # Training
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            beta=beta,
            optimizer=optimizer,
            gradient_clip=train_config["gradient_clip"]
        )

        # Validation with a fixed beta
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            beta=train_config["beta_max"]
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Beta: {beta:.3f} | "
            f"Train loss: {train_metrics['loss']:.3f} | "
            f"Val loss: {val_metrics['loss']:.3f} | "
            f"Val KL: {val_metrics['kl']:.3f} | "
            f"Val acc: {val_metrics['accuracy']:.2%}"
        )

        history.append({
            "epoch": epoch,
            "beta": beta,
            **{
                f"train_{k}": v
                for k, v in train_metrics.items()
            },
            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            }
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "vae_history.csv",
            index=False
        )

        # Save best model
        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_kwargs": model_kwargs,
                "val_loss": best_val_loss,
                "config": config
            }, CHECKPOINT_DIR / "vae_best.pt")

            print("Best model saved.")

    print("\nTraining completed!")


if __name__ == "__main__":
    main()