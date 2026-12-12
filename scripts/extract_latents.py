from pathlib import Path

import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.preprocessing.dataset import MolecularDataset
from scripts.evaluate_vae import load_model


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"

BATCH_SIZE = 256


@torch.no_grad()
def extract_latents(model, split, device):

    dataset = MolecularDataset(
        DATA_DIR / f"{split}.npy"
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    means = []
    logvars = []

    for batch in tqdm(loader, desc=f"Encoding {split}"):

        batch = batch.to(device)

        mu, logvar = model.encode(batch)

        means.append(mu.cpu())
        logvars.append(logvar.cpu())

    return {
        "mu": torch.cat(means, dim=0),
        "logvar": torch.cat(logvars, dim=0)
    }


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model = load_model(device)

    model.requires_grad_(False)
    model.eval()

    train = extract_latents(model, "train", device)
    val = extract_latents(model, "val", device)

    # Aggregate posterior statistics
    mean = train["mu"].mean(dim=0)

    variance = (
        train["mu"].var(dim=0, unbiased=False)
        + train["logvar"].exp().mean(dim=0)
    )

    std = variance.sqrt().clamp_min(1e-6)

    torch.save({
        "train": train,
        "val": val,
        "mean": mean,
        "std": std
    }, DATA_DIR / "latents.pt")

    print("\nTraining mu:", train["mu"].shape)
    print("Training logvar:", train["logvar"].shape)

    print("Validation mu:", val["mu"].shape)
    print("Validation logvar:", val["logvar"].shape)

    print("\nMean latent std:", std.mean().item())

    print(
        "Active dimensions:",
        (train["mu"].var(dim=0) > 0.01).sum().item()
    )

    print("\nLatent distributions saved!")


if __name__ == "__main__":
    main()