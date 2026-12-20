from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr


DATA_PATH = Path(
    "data/processed/lincs/forward_dataset.pt"
)

RESULTS_DIR = Path(
    "results/transcriptomic_diagnostics"
)


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False,
    )

    # Only use training data for diagnostics
    train = data["train"]

    condition = train["condition"].numpy()

    mean = data["condition_mean"].numpy().reshape(-1)
    std = data["condition_std"].numpy().reshape(-1)

    # Recover original gene expression scores
    raw = condition * std + mean

    expression = raw[:, :-1]

    dose = np.round(
        10 ** raw[:, -1],
        decimals=4,
    )

    metadata = pd.DataFrame({
        "SMILES": train["smiles"],
        "dose": dose,
    })

    generator = (
        rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=2048,
        )
    )

    results = []
    bins = np.linspace(0, 1, 11)

    plt.figure(figsize=(10, 6))

    for current_dose, group in metadata.groupby("dose"):

        indices = group.index.to_numpy()

        smiles = group["SMILES"].to_numpy()

        unique_smiles, inverse = np.unique(
            smiles,
            return_inverse=True,
        )

        n = len(unique_smiles)

        if n < 20:
            continue

        print(
            f"Dose: {current_dose} µM "
            f"| Molecules: {n}"
        )

        # Average repeated signatures of each molecule
        profiles = np.zeros(
            (n, expression.shape[1]),
            dtype=np.float32,
        )

        counts = np.bincount(inverse)

        np.add.at(
            profiles,
            inverse,
            expression[indices],
        )

        profiles /= counts[:, None]

        # Remove the average signature at this dose
        profiles -= profiles.mean(
            axis=0,
            keepdims=True,
        )

        profiles /= np.maximum(
            np.linalg.norm(
                profiles,
                axis=1,
                keepdims=True,
            ),
            1e-8,
        )

        # Transcriptomic cosine similarities
        biological = profiles @ profiles.T

        fingerprints = [
            generator.GetFingerprint(
                Chem.MolFromSmiles(s)
            )
            for s in unique_smiles
        ]

        # Chemical Tanimoto similarities
        chemical = np.asarray([
            DataStructs.BulkTanimotoSimilarity(
                fp,
                fingerprints,
            )
            for fp in fingerprints
        ], dtype=np.float32)

        # Keep distinct pairs only
        i, j = np.triu_indices(n, k=1)

        x = chemical[i, j]
        y = biological[i, j]

        correlation = spearmanr(
            x,
            y,
        ).statistic

        # Find closest chemical neighbor
        np.fill_diagonal(chemical, -1)

        nearest = chemical.argmax(axis=1)

        nearest_cosine = biological[
            np.arange(n),
            nearest,
        ].mean()

        high_similarity = x >= 0.5

        results.append({
            "dose_um": current_dose,
            "num_molecules": n,
            "num_pairs": len(x),
            "spearman": correlation,
            "mean_bio_cosine": y.mean(),
            "nearest_neighbor_cosine": nearest_cosine,
            "high_similarity_pairs": high_similarity.sum(),
            "high_similarity_cosine": (
                y[high_similarity].mean()
                if high_similarity.any()
                else np.nan
            ),
        })

        # Average biological similarity by Tanimoto bin
        centers = []
        averages = []

        for low, high in zip(bins[:-1], bins[1:]):

            mask = (x >= low) & (x < high)

            if mask.sum() < 30:
                continue

            centers.append((low + high) / 2)
            averages.append(y[mask].mean())

        plt.plot(
            centers,
            averages,
            marker="o",
            label=f"{current_dose} µM",
        )

    plt.xlabel("Chemical Tanimoto similarity")
    plt.ylabel("Centered transcriptomic cosine similarity")
    plt.title(
        "Chemical vs transcriptomic similarity"
    )

    plt.axhline(0, color="gray", linestyle="--")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "chemical_vs_transcriptomic.png",
        dpi=200,
    )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "similarity_analysis.csv",
        index=False,
    )

    print("\nDiagnostic results:")

    print(
        comparison.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()