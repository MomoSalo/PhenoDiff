from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.models.vae import MolecularVAE, vae_loss
from src.preprocessing.dataset import MolecularDataset
from src.preprocessing.tokenizer import MolecularTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"


def main():

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    dataset = MolecularDataset(
        DATA_DIR / "train.npy"
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    batch = next(iter(loader))

    model = MolecularVAE(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id
    )

    logits, mu, logvar, z = model(batch)

    targets = batch[:, 1:]

    loss, reconstruction, kl = vae_loss(
        logits,
        targets,
        mu,
        logvar,
        pad_id=tokenizer.pad_id
    )

    print("Input:", batch.shape)
    print("Mu:", mu.shape)
    print("Log variance:", logvar.shape)
    print("Latent vector:", z.shape)
    print("Output logits:", logits.shape)
    print("Targets:", targets.shape)

    print("\nTotal loss:", loss.item())
    print("Reconstruction loss:", reconstruction.item())
    print("KL divergence:", kl.item())

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)

    loss.backward()

    print("Backpropagation successful!")


if __name__ == "__main__":
    main()