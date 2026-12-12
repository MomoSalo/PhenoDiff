import sys
import torch
import numpy as np
import pandas as pd
import rdkit
import selfies as sf

from rdkit import Chem
from rdkit.Chem import Descriptors


def main():
    print("=" * 50)
    print("PhenoDiff - Environment Check")
    print("=" * 50)

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Pandas: {pd.__version__}")
    print(f"RDKit: {rdkit.__version__}")
    print(f"SELFIES: {sf.__version__}")

    # GPU availability
    print(f"\nCUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Molecular representation test
    smiles = "CCO"
    molecule = Chem.MolFromSmiles(smiles)
    selfies = sf.encoder(smiles)

    print("\nMolecular representation test:")
    print(f"SMILES: {smiles}")
    print(f"SELFIES: {selfies}")
    print(f"Molecular weight: {Descriptors.MolWt(molecule):.2f}")

    # PyTorch test
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    x = torch.randn(4, 64, device=device)

    print(f"\nTensor shape: {x.shape}")
    print(f"Device: {x.device}")

    print("\nEnvironment successfully configured!")


if __name__ == "__main__":
    main()