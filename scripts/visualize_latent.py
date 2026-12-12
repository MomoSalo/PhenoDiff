from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

from src.preprocessing.dataset import MolecularDataset
from scripts.evaluate_vae import load_model


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"


@torch.no_grad()
def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = load_model(device)

    dataset = MolecularDataset(
        DATA_DIR / "val.npy"
    )

    smiles = pd.read_csv(
        DATA_DIR / "val.csv"
    )["SMILES"]

    indices = torch.randperm(
        len(dataset)
    )[:5000]

    latents = []

    for idx in indices.split(128):

        batch = dataset.data[idx].to(device)

        mu, _ = model.encode(batch)

        latents.append(mu.cpu().numpy())

    Z = np.concatenate(latents, axis=0)

    print("Latent matrix:", Z.shape)

    pca = PCA(n_components=2)

    Z_2D = pca.fit_transform(Z)

    print(
        "Explained variance:",
        pca.explained_variance_ratio_
    )

    molecules = [
        Chem.MolFromSmiles(smiles.iloc[int(i)])
        for i in indices
    ]

    properties = {
        "QED": [QED.qed(m) for m in molecules],
        "MolWt": [
            Descriptors.MolWt(m) for m in molecules
        ],
        "LogP": [
            Descriptors.MolLogP(m) for m in molecules
        ]
    }

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5)
    )

    for ax, (name, values) in zip(
        axes,
        properties.items()
    ):

        scatter = ax.scatter(
            Z_2D[:, 0],
            Z_2D[:, 1],
            c=values,
            cmap="viridis",
            s=8,
            alpha=0.7
        )

        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

        fig.colorbar(
            scatter,
            ax=ax,
            label=name
        )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "vae_latent_pca.png",
        dpi=200
    )

    print(
        "Mean latent standard deviation:",
        Z.std(axis=0).mean()
    )

    print(
        "Active latent dimensions:",
        (Z.var(axis=0) > 0.01).sum()
    )

    plt.show()


if __name__ == "__main__":
    main()