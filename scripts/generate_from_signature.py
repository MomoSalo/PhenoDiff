import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from rdkit import Chem
from rdkit.Chem import Draw

from src.preprocessing.tokenizer import MolecularTokenizer

from scripts.evaluate_vae import load_model

from scripts.evaluate_diffusion import decode_latents

from scripts.evaluate_conditional_flow_matching import (
    load_conditional_model,
    sample_latents,
)

from scripts.train_transcriptomic_predictor import (
    build_features,
)

from scripts.evaluate_transcriptomic_consistency import (
    compute_scores,
)


def parse_args():

    parser = argparse.ArgumentParser()

    source = parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument("--signature", type=Path)
    source.add_argument("--test-index", type=int)

    parser.add_argument("--dose", type=float)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/inference"),
    )

    return parser.parse_args()


def load_signature(args, checkpoint):

    genes = [
        str(g)
        for g in checkpoint["gene_ids"]
    ]

    mean = checkpoint["condition_mean"].numpy().reshape(-1)
    std = checkpoint["condition_std"].numpy().reshape(-1)

    if args.signature is not None:

        df = pd.read_csv(
            args.signature,
            dtype={"gene_id": str},
        )

        if df["gene_id"].duplicated().any():
            raise ValueError("Duplicate gene IDs")

        scores = df.set_index("gene_id")["score"]

        missing = set(genes) - set(scores.index)

        if missing:
            raise ValueError(
                f"Missing {len(missing)} required genes"
            )

        signature = pd.to_numeric(
            scores.reindex(genes),
            errors="raise",
        ).to_numpy(dtype=np.float32)

        dose = args.dose

    else:

        data = torch.load(
            "data/processed/lincs/conditional_dataset.pt",
            map_location="cpu",
            weights_only=False,
        )

        if not 0 <= args.test_index < len(
            data["test"]["condition"]
        ):
            raise IndexError("Invalid test index")

        assert [
            str(g) for g in data["gene_ids"]
        ] == genes

        np.testing.assert_allclose(
            data["condition_mean"].numpy().reshape(-1),
            mean,
        )

        np.testing.assert_allclose(
            data["condition_std"].numpy().reshape(-1),
            std,
        )

        condition = data["test"]["condition"][
            args.test_index
        ].numpy()

        raw = condition * std + mean

        signature = raw[:-1]

        dose = (
            args.dose
            if args.dose is not None
            else float(10 ** raw[-1])
        )

        print(
            "Reference molecule:",
            data["test"]["smiles"][args.test_index],
        )

    if dose is None or not np.isfinite(dose) or dose <= 0:

        raise ValueError("A positive dose is required")

    if not np.isfinite(signature).all():

        raise ValueError("Invalid transcriptomic scores")

    return signature, dose, genes


@torch.no_grad()
def main():

    args = parse_args()

    if args.num_samples <= 0:
        raise ValueError("Number of samples must be positive")

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # ----------------------------------------
    # Load models
    # ----------------------------------------

    tokenizer = MolecularTokenizer.load(
        "data/processed/vocab.json"
    )

    vae = load_model(device)

    flow, checkpoint = load_conditional_model(device)

    predictor = joblib.load(
        "checkpoints/transcriptomic_predictor_extended.joblib"
    )

    # ----------------------------------------
    # Load target transcriptomic signature
    # ----------------------------------------

    signature, dose, genes = load_signature(
        args,
        checkpoint,
    )

    print("Target signature:", signature.shape)
    print("Dose:", dose, "µM")
    print("Number of samples:", args.num_samples)

    pd.DataFrame({
        "gene_id": genes,
        "score": signature,
    }).to_csv(
        args.output_dir / "target_signature.csv",
        index=False,
    )

    condition = np.concatenate([
        signature,
        [np.log10(dose)],
    ]).astype(np.float32)

    condition_mean = (
        checkpoint["condition_mean"].numpy().reshape(-1)
    )

    condition_std = (
        checkpoint["condition_std"].numpy().reshape(-1)
    )

    condition = (
        condition - condition_mean
    ) / condition_std

    condition_tensor = torch.tensor(
        condition,
        dtype=torch.float32,
        device=device,
    )

    condition_tensor = condition_tensor.repeat(
        args.num_samples,
        1,
    )

    # ----------------------------------------
    # Conditional generation
    # ----------------------------------------

    noise = torch.randn(
        args.num_samples,
        checkpoint["latent_dim"],
        device=device,
    )

    z_normalized = sample_latents(
        flow,
        noise,
        condition_tensor,
        method="conditional",
    )

    z = (
        z_normalized
        * checkpoint["latent_std"].to(device)
        + checkpoint["latent_mean"].to(device)
    )

    df = decode_latents(
        vae,
        tokenizer,
        z,
    )

    df["candidate_id"] = np.arange(len(df))

    valid = df["valid"] & df["SMILES"].notna()

    print("Validity:", valid.mean())

    df["dose_um"] = dose

    if not valid.any():

        df.to_csv(
            args.output_dir / "molecules.csv",
            index=False,
        )

        print("No valid molecules generated.")
        return

    # ----------------------------------------
    # Forward transcriptomic prediction
    # ----------------------------------------

    np.testing.assert_allclose(
        predictor["condition_mean"],
        condition_mean,
    )

    np.testing.assert_allclose(
        predictor["condition_std"],
        condition_std,
    )

    assert [
        str(g) for g in predictor["gene_ids"]
    ] == genes

    X = build_features(
        df.loc[valid, "SMILES"].tolist(),
        np.full(
            valid.sum(),
            condition[-1],
        ),
    )

    predicted = predictor["model"].predict(X)

    target = np.tile(
        condition[:-1],
        (len(predicted), 1),
    )

    mse, cosine, pearson, centered = compute_scores(
        target,
        predicted,
        condition_mean[:-1],
        condition_std[:-1],
    )

    df.loc[valid, "transcriptomic_mse"] = mse
    df.loc[valid, "transcriptomic_cosine"] = cosine
    df.loc[valid, "transcriptomic_pearson"] = pearson
    df.loc[valid, "centered_cosine"] = centered

    # Save complete predicted signatures
    predicted_raw = (
        predicted * condition_std[:-1]
        + condition_mean[:-1]
    )

    signatures_df = pd.DataFrame(
        predicted_raw,
        columns=genes,
    )

    signatures_df.insert(
        0,
        "candidate_id",
        df.loc[valid, "candidate_id"].to_numpy(),
    )

    signatures_df.to_csv(
        args.output_dir / "predicted_signatures.csv",
        index=False,
    )

    # ----------------------------------------
    # Rank and save molecules
    # ----------------------------------------

    df = df.sort_values(
        "transcriptomic_cosine",
        ascending=False,
        na_position="last",
    )

    df.to_csv(
        args.output_dir / "molecules.csv",
        index=False,
    )

    top = (
        df[df["valid"]]
        .drop_duplicates("SMILES")
        .head(12)
    )

    print("\nTop candidates:")

    print(
        top[[
            "SMILES",
            "QED",
            "MolWt",
            "LogP",
            "transcriptomic_cosine",
        ]].round(4).to_string(index=False)
    )

    # ----------------------------------------
    # Visualize molecular structures
    # ----------------------------------------

    molecules = [
        Chem.MolFromSmiles(s)
        for s in top["SMILES"]
    ]

    legends = [
        f"Cosine: {c:.3f} | QED: {q:.3f}"
        for c, q in zip(
            top["transcriptomic_cosine"],
            top["QED"],
        )
    ]

    image = Draw.MolsToGridImage(
        molecules,
        molsPerRow=4,
        subImgSize=(300, 250),
        legends=legends,
    )

    image.save(
        args.output_dir / "top_molecules.png"
    )

    print("\nResults saved in:", args.output_dir)


if __name__ == "__main__":
    main()