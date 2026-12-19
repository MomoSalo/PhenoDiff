from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main():

    files = {
        "MOSES": "reference_properties.csv",
        "Standard Gaussian": "standard_gaussian_molecules.csv",
        "Empirical posterior": "empirical_posterior_molecules.csv",
        "DDPM V2": "ddpm_molecules.csv",
        "Flow Matching": "flow_matching_molecules.csv"
    }

    properties = [
        "QED",
        "MolWt",
        "LogP",
        "NumRotatableBonds"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    for label, filename in files.items():

        df = pd.read_csv(RESULTS_DIR / filename)

        for ax, prop in zip(
            axes.flatten(),
            properties
        ):

            sns.kdeplot(
                data=df,
                x=prop,
                ax=ax,
                label=label,
                linewidth=2,
                warn_singular=False
            )

            ax.set_title(prop)
            ax.grid(alpha=0.2)

            if prop == "QED":
                ax.set_xlim(0, 1)

    for ax in axes.flatten():
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "generative_models_comparison.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()