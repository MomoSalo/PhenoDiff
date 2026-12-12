from pathlib import Path

import torch
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Draw, QED

from src.preprocessing.dataset import MolecularDataset
from src.preprocessing.tokenizer import MolecularTokenizer

from src.evaluation.molecular_metrics import canonicalize
from scripts.evaluate_vae import load_model


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"


@torch.no_grad()
def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    model = load_model(device)

    dataset = MolecularDataset(
        DATA_DIR / "val.npy"
    )

    x_a = dataset[0].unsqueeze(0).to(device)
    x_b = dataset[100].unsqueeze(0).to(device)

    z_a, _ = model.encode(x_a)
    z_b, _ = model.encode(x_b)

    print("Original molecule A:")
    print(tokenizer.decode(x_a[0].cpu()))

    print("\nOriginal molecule B:")
    print(tokenizer.decode(x_b[0].cpu()))

    alphas = torch.linspace(
        0, 1, 11,
        device=device
    ).unsqueeze(1)

    Z = (
        (1 - alphas) * z_a
        + alphas * z_b
    )

    sequences = model.generate(
        z=Z,
        eos_id=tokenizer.eos_id,
        max_length=tokenizer.max_length,
        greedy=True
    )

    molecules = []
    legends = []
    records = []

    for alpha, sequence in zip(
        alphas.cpu(),
        sequences.cpu()
    ):

        try:
            smiles = canonicalize(
                tokenizer.decode(sequence)
            )

        except Exception:
            smiles = None

        value = alpha.item()

        print(f"Alpha={value:.1f}: {smiles}")

        records.append({
            "alpha": value,
            "SMILES": smiles
        })

        if smiles is not None:

            mol = Chem.MolFromSmiles(smiles)

            molecules.append(mol)

            legends.append(
                f"Alpha={value:.1f} | QED={QED.qed(mol):.2f}"
            )

    pd.DataFrame(records).to_csv(
        RESULTS_DIR / "vae_interpolation.csv",
        index=False
    )

    if molecules:

        image = Draw.MolsToGridImage(
            molecules,
            molsPerRow=4,
            subImgSize=(280, 280),
            legends=legends
        )

        image.save(
            RESULTS_DIR / "vae_interpolation.png"
        )


if __name__ == "__main__":
    main()