from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, QED


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "moses.csv"
RESULTS_DIR = ROOT / "results"


def main():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nNumber of missing values:")
    print(df.isnull().sum())

    print("\nDataset splits:")
    print(df["SPLIT"].value_counts())

    train_df = df[df["SPLIT"] == "train"]

    print("\nFirst 10 training molecules:")
    print(train_df.head(10))

    print("\nDuplicate SMILES:")
    print(df["SMILES"].duplicated().sum())

    # Sample training molecules
    sample = train_df.sample(1000, random_state=42)

    molecules = [
        Chem.MolFromSmiles(smiles)
        for smiles in sample["SMILES"]
    ]

    valid_molecules = [
        mol for mol in molecules if mol is not None
    ]

    validity = len(valid_molecules) / len(molecules)

    print(f"\nChemical validity: {validity:.2%}")

    # Compute molecular properties
    properties = pd.DataFrame([
        {
            "SMILES": Chem.MolToSmiles(mol),
            "MolWt": Descriptors.MolWt(mol),
            "LogP": Descriptors.MolLogP(mol),
            "QED": QED.qed(mol),
            "NumAtoms": mol.GetNumAtoms(),
            "NumRotatableBonds": Descriptors.NumRotatableBonds(mol)
        }
        for mol in valid_molecules
    ])

    print("\nMolecular properties:")
    print(properties.describe())

    # Visualize molecular structures
    image = Draw.MolsToGridImage(
        valid_molecules[:12],
        molsPerRow=4,
        subImgSize=(250, 250),
        legends=[
            f"QED: {QED.qed(mol):.2f}"
            for mol in valid_molecules[:12]
        ]
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    image.save(RESULTS_DIR / "molecule_samples.png")

    properties.to_csv(
        RESULTS_DIR / "sample_properties.csv",
        index=False
    )

    print("\nExploration completed!")


if __name__ == "__main__":
    main()