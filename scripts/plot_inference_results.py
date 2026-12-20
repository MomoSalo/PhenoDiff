import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/inference"),
    )

    args = parser.parse_args()

    directory = args.input_dir

    # Load inference results
    molecules = pd.read_csv(
        directory / "molecules.csv"
    )

    target = pd.read_csv(
        directory / "target_signature.csv",
        dtype={"gene_id": str},
    )

    predictions = pd.read_csv(
        directory / "predicted_signatures.csv"
    ).set_index("candidate_id")

    valid = molecules[
        molecules["valid"]
    ].dropna(
        subset=["transcriptomic_cosine"]
    ).copy()

    if valid.empty:
        raise ValueError("No valid predictions found.")

    # Best candidate according to predicted similarity
    best = valid.sort_values(
        "transcriptomic_cosine",
        ascending=False,
    ).iloc[0]

    candidate_id = int(best["candidate_id"])

    genes = target["gene_id"].tolist()

    y_true = target["score"].to_numpy()

    y_pred = predictions.loc[
        candidate_id, genes
    ].to_numpy(dtype=float)

    # ----------------------------------------
    # Figure 1: Transcriptomic comparison
    # ----------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6),
    )

    axes[0].scatter(
        y_true,
        y_pred,
        alpha=0.4,
        s=15,
        color="royalblue",
    )

    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())

    axes[0].plot(
        [low, high],
        [low, high],
        "--",
        color="gray",
        label="Perfect prediction",
    )

    axes[0].set_xlim(low, high)
    axes[0].set_ylim(low, high)

    axes[0].set_xlabel("Target gene expression score")
    axes[0].set_ylabel("Predicted gene expression score")

    axes[0].set_title(
        "Target vs predicted signature\n"
        f"Cosine = {best['transcriptomic_cosine']:.3f}"
    )

    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # 16 most strongly perturbed target genes
    indices = np.argsort(
        np.abs(y_true)
    )[-16:]

    indices = indices[
        np.argsort(y_true[indices])
    ]

    positions = np.arange(len(indices))

    axes[1].barh(
        positions - 0.2,
        y_true[indices],
        height=0.4,
        label="Target",
        color="steelblue",
    )

    axes[1].barh(
        positions + 0.2,
        y_pred[indices],
        height=0.4,
        label="Predicted",
        color="darkorange",
    )

    axes[1].set_yticks(positions)

    axes[1].set_yticklabels([
        genes[i] for i in indices
    ])

    axes[1].set_xlabel("Gene expression score")
    axes[1].set_title("Most perturbed target genes")

    axes[1].axvline(
        0,
        color="gray",
        linewidth=0.8,
    )

    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        directory / "transcriptomic_profile.png",
        dpi=200,
    )

    plt.close(fig)

    # ----------------------------------------
    # Figure 2: Chemical vs biological scores
    # ----------------------------------------

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        valid["QED"],
        valid["transcriptomic_cosine"],
        c=valid["MolWt"],
        cmap="viridis",
        alpha=0.75,
        s=35,
    )

    ax.scatter(
        best["QED"],
        best["transcriptomic_cosine"],
        marker="*",
        s=200,
        color="red",
        label="Highest predicted cosine",
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Molecular weight",
    )

    ax.set_xlabel("QED")
    ax.set_ylabel("Predicted transcriptomic cosine")
    ax.set_title("Generated molecular candidates")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        directory / "candidate_landscape.png",
        dpi=200,
    )

    plt.close(fig)

    # ----------------------------------------
    # Figure 3: Generator comparison
    # ----------------------------------------

    comparison = pd.read_csv(
        "results/transcriptomic_consistency/comparison.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
    )

    colors = [
        "steelblue",
        "darkorange",
        "seagreen",
    ]

    for ax, metric, title in zip(
        axes,
        ["mean_cosine", "mean_best_cosine"],
        ["Mean cosine", "Mean best cosine"],
    ):

        bars = ax.bar(
            comparison["method"],
            comparison[metric],
            color=colors,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
        )

        ax.set_title(title)
        ax.set_ylim(
            0,
            comparison[metric].max() * 1.2,
        )

        ax.set_ylabel("Cosine similarity")
        ax.grid(axis="y", alpha=0.2)

    axes[0].axhline(
        comparison["dose_baseline_cosine"].mean(),
        linestyle="--",
        color="gray",
        label="Dose-only baseline",
    )

    axes[0].legend()

    fig.tight_layout()

    fig.savefig(
        directory / "generator_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    print("Best candidate SMILES:", best["SMILES"])
    print("QED:", best["QED"])
    print("Predicted cosine:", best["transcriptomic_cosine"])

    print("\nPlots saved in:", directory)


if __name__ == "__main__":
    main()