from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from rdkit import Chem, RDLogger

from src.evaluation.molecular_metrics import canonicalize


RAW_DIR = Path("data/raw/lincs")
DATA_DIR = Path("data/processed/lincs")

BATCH_SIZE = 128

RDLogger.DisableLog("rdApp.error")


def load_metadata(name):

    paths = sorted(
        RAW_DIR.glob(f"*{name}*.txt*")
    )

    if not paths:
        raise FileNotFoundError(name)

    return pd.read_csv(
        paths[0],
        sep="\t",
        dtype=str,
        low_memory=False,
    )


def valid_molecule(smiles):

    if not isinstance(smiles, str):
        return None

    mol = Chem.MolFromSmiles(smiles)

    if mol is None or mol.GetNumAtoms() == 0:
        return None

    if len(Chem.GetMolFrags(mol)) != 1:
        return None

    return canonicalize(smiles)


def molecular_key(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=False,
    )


def decode_ids(array):

    return [
        x.decode("utf-8")
        if isinstance(x, bytes)
        else str(x)
        for x in array.reshape(-1)
    ]


def main():

    # ----------------------------------------
    # Load original dataset
    # ----------------------------------------

    original = torch.load(
        DATA_DIR / "conditional_dataset.pt",
        map_location="cpu",
        weights_only=False,
    )

    known_smiles = {
        s
        for split in ["train", "val", "test"]
        for s in original[split]["smiles"]
    }

    known_keys = {
        molecular_key(s)
        for s in known_smiles
    }

    print("Existing unique molecules:", len(known_smiles))

    # ----------------------------------------
    # Load LINCS metadata
    # ----------------------------------------

    sig_info = load_metadata("sig_info")
    pert_info = load_metadata("pert_info")

    signatures = sig_info[
        (sig_info["pert_type"] == "trt_cp")
        & (sig_info["cell_id"] == "MCF7")
        & (
            sig_info["pert_itime"].str.fullmatch(
                r"\s*24(?:\.0+)?\s*h\s*",
                case=False,
                na=False,
            )
        )
    ].copy()

    # Convert dose to micromolar
    signatures["dose_um"] = pd.to_numeric(
        signatures["pert_idose"].str.extract(
            r"^\s*(\d+(?:\.\d+)?)\s*[uµμ]m\s*$",
            flags=re.IGNORECASE,
        )[0],
        errors="coerce",
    )

    signatures = signatures[
        signatures["dose_um"].notna()
        & (signatures["dose_um"] > 0)
    ]

    # ----------------------------------------
    # Molecular structures
    # ----------------------------------------

    pert_info["SMILES"] = (
        pert_info["canonical_smiles"]
        .apply(valid_molecule)
    )

    pert_info = (
        pert_info.dropna(subset=["SMILES"])
        .drop_duplicates("pert_id")
    )

    pert_info["molecular_key"] = (
        pert_info["SMILES"].apply(molecular_key)
    )

    # Exclude molecules already in train/val/test
    new_molecules = pert_info[
        ~pert_info["molecular_key"].isin(known_keys)
    ]

    metadata = signatures.merge(
        new_molecules[["pert_id", "SMILES"]],
        on="pert_id",
        how="inner",
    ).drop_duplicates("sig_id")

    print(
        "Additional unique molecules:",
        metadata["SMILES"].nunique(),
    )

    print(
        "Additional signatures:",
        len(metadata),
    )

    if metadata.empty:
        raise ValueError("No additional signatures found.")

    # ----------------------------------------
    # Extract transcriptomic signatures
    # ----------------------------------------

    gene_ids = [
        str(g)
        for g in original["gene_ids"]
    ]

    gctx_path = RAW_DIR / "lincs_level5.gctx"

    expressions = []
    doses = []
    smiles = []
    signature_ids = []

    with h5py.File(gctx_path, "r") as f:

        matrix = f["0/DATA/0/matrix"]

        row_ids = decode_ids(
            f["0/META/ROW/id"][:]
        )

        col_ids = decode_ids(
            f["0/META/COL/id"][:]
        )

        gene_index = {
            gene: i
            for i, gene in enumerate(row_ids)
        }

        signature_index = {
            sig: i
            for i, sig in enumerate(col_ids)
        }

        gene_positions = np.array([
            gene_index[gene]
            for gene in gene_ids
        ])

        metadata = metadata[
            metadata["sig_id"].isin(signature_index)
        ].copy()

        metadata["position"] = (
            metadata["sig_id"].map(signature_index)
        )

        metadata = metadata.sort_values("position")

        print("GCTX matrix shape:", matrix.shape)

        for start in tqdm(
            range(0, len(metadata), BATCH_SIZE),
            desc="Extracting additional signatures",
        ):

            batch = metadata.iloc[
                start:start + BATCH_SIZE
            ]

            positions = (
                batch["position"].to_numpy(dtype=np.int64)
            )

            if matrix.shape == (
                len(col_ids),
                len(row_ids),
            ):

                values = matrix[positions, :]
                values = values[:, gene_positions]

            elif matrix.shape == (
                len(row_ids),
                len(col_ids),
            ):

                values = matrix[:, positions].T
                values = values[:, gene_positions]

            else:

                raise ValueError(
                    "Unexpected GCTX matrix shape."
                )

            values = np.asarray(
                values,
                dtype=np.float32,
            )

            valid = np.isfinite(values).all(axis=1)

            if not valid.any():
                continue

            expressions.append(values[valid])

            doses.extend(
                batch["dose_um"].to_numpy()[valid]
            )

            smiles.extend(
                batch["SMILES"].to_numpy()[valid]
            )

            signature_ids.extend(
                batch["sig_id"].to_numpy()[valid]
            )

    if not expressions:
        raise ValueError("No valid signatures extracted.")

    expression = np.concatenate(
        expressions,
        axis=0,
    )

    # ----------------------------------------
    # Construct normalized conditions
    # ----------------------------------------

    log_dose = np.log10(
        np.asarray(doses, dtype=np.float32)
    ).reshape(-1, 1)

    new_condition = torch.from_numpy(
        np.concatenate(
            [expression, log_dose],
            axis=1,
        )
    ).float()

    mean = original["condition_mean"].float().reshape(-1)
    std = original["condition_std"].float().reshape(-1)

    # Reuse the original normalization
    new_condition = (new_condition - mean) / std

    # ----------------------------------------
    # Extend training dataset only
    # ----------------------------------------

    dataset = {
        "gene_ids": original["gene_ids"],
        "condition_mean": original["condition_mean"],
        "condition_std": original["condition_std"],

        "train": {
            "condition": torch.cat(
                [
                    original["train"]["condition"],
                    new_condition,
                ],
                dim=0,
            ),

            "smiles": (
                list(original["train"]["smiles"])
                + smiles
            ),
        },

        "val": {
            "condition": original["val"]["condition"],
            "smiles": original["val"]["smiles"],
        },

        "test": {
            "condition": original["test"]["condition"],
            "smiles": original["test"]["smiles"],
        },
    }

    torch.save(
        dataset,
        DATA_DIR / "forward_dataset.pt",
    )

    # Save added metadata
    pd.DataFrame({
        "sig_id": signature_ids,
        "SMILES": smiles,
        "dose_um": doses,
    }).to_csv(
        DATA_DIR / "forward_additional_metadata.csv",
        index=False,
    )

    print("\nExtended dataset:")

    for split in ["train", "val", "test"]:

        print(
            split,
            "| Signatures:",
            len(dataset[split]["condition"]),
            "| Unique molecules:",
            len(set(dataset[split]["smiles"])),
        )

    print("\nDataset saved successfully!")


if __name__ == "__main__":
    main()