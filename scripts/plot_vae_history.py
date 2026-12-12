from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main():

    df = pd.read_csv(
        RESULTS_DIR / "vae_history.csv"
    )

    metrics = {
        "loss": "Total loss",
        "reconstruction": "Reconstruction loss",
        "kl": "KL divergence",
        "accuracy": "Token accuracy"
    }

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    for ax, (metric, title) in zip(
        axes.flatten(),
        metrics.items()
    ):

        ax.plot(
            df["epoch"],
            df[f"train_{metric}"],
            label="Training"
        )

        ax.plot(
            df["epoch"],
            df[f"val_{metric}"],
            label="Validation"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "vae_training_curves.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()