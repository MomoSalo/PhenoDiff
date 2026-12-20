from pathlib import Path
from collections import Counter

import pandas as pd

from tqdm import tqdm
from rdkit import Chem, RDLogger

from src.preprocessing.tokenizer import MolecularTokenizer


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw/lincs"
OUTPUT_DIR = ROOT / "data/processed/lincs"

RDLogger.DisableLog("rdApp.error")


def check_molecule(smiles, tokenizer):

    try:

        mol = Chem.MolFromSmiles(smiles)

        if mol is None or mol.GetNumAtoms() == 0:
            return None, "invalid_smiles"

        if len(Chem.GetMolFrags(mol)) != 1:
            return None, "multiple_fragments"

        canonical = Chem.MolToSmiles(mol)

        # Check SELFIES vocabulary and sequence length
        tokens = tokenizer.tokenize(canonical)
        ids = tokenizer.encode(tokens)

        # Verify encoding-decoding consistency
        decoded = tokenizer.decode(ids)
        decoded_mol = Chem.MolFromSmiles(decoded)

        if decoded_mol is None:
            return None, "invalid_decoding"

        if Chem.MolToSmiles(decoded_mol) != canonical:
            return None, "roundtrip_mismatch"

        return canonical, "compatible"

    except ValueError as error:

        return None, str(error)

    except Exception:

        return None, "encoding_failure"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = MolecularTokenizer.load(
        ROOT / "data/processed/vocab.json"
    )

    # Load metadata
    sig = pd.read_csv(
        RAW_DIR /
        "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
        sep="\t",
        dtype=str,
        na_values=["-666", "-666.0", "restricted"]
    )

    pert = pd.read_csv(
        RAW_DIR /
        "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
        sep="\t",
        dtype=str,
        na_values=["-666", "-666.0", "restricted"]
    )

    # Keep chemical perturbations
    sig = sig[sig["pert_type"] == "trt_cp"].copy()

    print("Compound signatures:", len(sig))
    print("Unique compound IDs:", sig["pert_id"].nunique())

    # Retrieve molecular structures
    if "canonical_smiles" not in pert.columns:
        raise ValueError(
            f"SMILES column missing: {pert.columns.tolist()}"
        )

    pert = pert[
        ["pert_id", "canonical_smiles"]
    ].dropna().drop_duplicates()

    pert = pert[
        pert["pert_id"].isin(sig["pert_id"])
    ]

    # Check compatibility with our existing VAE tokenizer
    records = []
    stats = Counter()

    for row in tqdm(
        pert.itertuples(index=False),
        total=len(pert),
        desc="Checking molecular compatibility"
    ):

        smiles, status = check_molecule(
            row.canonical_smiles,
            tokenizer
        )

        stats[status] += 1

        if smiles is not None:

            records.append({
                "pert_id": row.pert_id,
                "SMILES": smiles
            })

    print("\nCompatibility results:")

    for name, count in stats.items():
        print(f"{name}: {count}")

    compatible = pd.DataFrame(
        records,
        columns=["pert_id", "SMILES"]
    ).drop_duplicates()

    # Remove ambiguous mappings
    compatible = compatible[
        ~compatible["pert_id"].duplicated(keep=False)
    ]

    print(
        "\nCompatible unique molecules:",
        compatible["SMILES"].nunique()
    )

    # Match signatures and molecular structures
    pairs = sig.merge(
        compatible,
        on="pert_id",
        how="inner"
    )

    context_columns = [
        "cell_id",
        "pert_idose",
        "pert_itime"
    ]

    pairs = pairs.dropna(
        subset=context_columns + ["sig_id"]
    )

    for col in context_columns:
        pairs[col] = pairs[col].str.strip()

    for col in ["pert_idose", "pert_itime"]:

        pairs[col] = pairs[col].str.lower()

        pairs = pairs[
            ~pairs[col].str.startswith("-666")
        ]

    pairs = pairs.drop_duplicates(
        subset=["sig_id", "SMILES"]
    )

    # Rank experimental contexts
    contexts = pairs.groupby(
        context_columns
    ).agg(
        signatures=("sig_id", "nunique"),
        unique_molecules=("SMILES", "nunique")
    ).reset_index()

    contexts = contexts.sort_values(
        "unique_molecules",
        ascending=False
    )

    print("\nTop experimental contexts:")
    print(contexts.head(15).to_string(index=False))

    if contexts.empty:
        raise RuntimeError(
            "No compatible experimental context found."
        )

    # Select context with most distinct molecules
    best = contexts.iloc[0]

    selected = pairs[
        (pairs["cell_id"] == best["cell_id"])
        & (pairs["pert_idose"] == best["pert_idose"])
        & (pairs["pert_itime"] == best["pert_itime"])
    ].copy()

    print("\nSelected context:")
    print(best.to_string())

    # Save outputs
    compatible.to_csv(
        OUTPUT_DIR / "compatible_molecules.csv",
        index=False
    )

    contexts.to_csv(
        OUTPUT_DIR / "context_statistics.csv",
        index=False
    )

    selected.to_csv(
        OUTPUT_DIR / "selected_signatures.csv",
        index=False
    )

    print("\nContext selection completed!")


if __name__ == "__main__":
    main()