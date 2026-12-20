from pathlib import Path

import numpy as np
import pandas as pd
import torch
import joblib

from scripts.train_transcriptomic_predictor import (
    build_features,
    row_cosine_similarity,
)


DATA_PATH = Path(
    "data/processed/lincs/conditional_dataset.pt"
)

PREDICTOR_PATH = Path(
    "checkpoints/transcriptomic_predictor_extended.joblib"
)

GENERATION_DIR = Path(
    "results/conditional"
)

RESULTS_DIR = Path(
    "results/transcriptomic_consistency"
)

METHODS = [
    "conditional",
    "unconditional",
    "shuffled",
]


def compute_scores(y_true, y_pred, mean, std):

    true_raw = y_true * std + mean
    pred_raw = y_pred * std + mean

    mse = np.mean(
        (true_raw - pred_raw) ** 2,
        axis=1,
    )

    cosine = row_cosine_similarity(
        true_raw,
        pred_raw,
    )

    pearson = row_cosine_similarity(
        true_raw - true_raw.mean(axis=1, keepdims=True),
        pred_raw - pred_raw.mean(axis=1, keepdims=True),
    )

    centered_cosine = row_cosine_similarity(
        true_raw - mean,
        pred_raw - mean,
    )

    return mse, cosine, pearson, centered_cosine


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load original test signatures
    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False,
    )

    test = data["test"]

    # Load pretrained forward predictor
    checkpoint = joblib.load(PREDICTOR_PATH)

    model = checkpoint["model"]
    dose_model = checkpoint["dose_model"]

    condition_mean = np.asarray(
        checkpoint["condition_mean"]
    ).reshape(-1)

    condition_std = np.asarray(
        checkpoint["condition_std"]
    ).reshape(-1)

    gene_mean = condition_mean[:-1]
    gene_std = condition_std[:-1]

    # Verify identical normalization and gene ordering
    np.testing.assert_allclose(
        condition_mean,
        data["condition_mean"].numpy().reshape(-1),
    )

    np.testing.assert_allclose(
        condition_std,
        data["condition_std"].numpy().reshape(-1),
    )

    assert list(checkpoint["gene_ids"]) == list(data["gene_ids"])

    results = []

    for method in METHODS:

        print(f"\nEvaluating: {method}")

        df = pd.read_csv(
            GENERATION_DIR / f"{method}_molecules.csv"
        )

        df = df[
            df["valid"] & df["SMILES"].notna()
        ].copy()

        # Recover the desired transcriptomic signatures
        indices = df["target_id"].to_numpy(
            dtype=np.int64
        )

        conditions = test["condition"][
            indices.tolist()
        ].numpy()

        y_true = conditions[:, :-1]

        dose = conditions[:, -1]

        # Molecular fingerprints + normalized dose
        X = build_features(
            df["SMILES"].tolist(),
            dose,
        )

        # Predict transcriptomic signatures
        y_pred = model.predict(X)

        # Dose-only baseline
        y_baseline = dose_model.predict(
            X[:, -2:]
        )

        mse, cosine, pearson, centered = compute_scores(
            y_true,
            y_pred,
            gene_mean,
            gene_std,
        )

        _, baseline_cosine, _, baseline_centered = (
            compute_scores(
                y_true,
                y_baseline,
                gene_mean,
                gene_std,
            )
        )

        df["dose_um"] = (
            10 ** (
                dose * condition_std[-1]
                + condition_mean[-1]
            )
        )

        df["transcriptomic_mse"] = mse
        df["transcriptomic_cosine"] = cosine
        df["transcriptomic_pearson"] = pearson
        df["centered_cosine"] = centered
        df["dose_baseline_cosine"] = baseline_cosine

        df["cosine_gain_over_dose"] = (
            cosine - baseline_cosine
        )

        df.to_csv(
            RESULTS_DIR / f"{method}_scores.csv",
            index=False,
        )

        # Save complete transcriptomic signatures
        np.savez_compressed(
            RESULTS_DIR / f"{method}_signatures.npz",

            predicted=y_pred * gene_std + gene_mean,

            target=y_true * gene_std + gene_mean,

            smiles=df["SMILES"].to_numpy(dtype=str),

            target_ids=indices,

            gene_ids=np.asarray(
                data["gene_ids"],
                dtype=str,
            ),
        )

        results.append({
            "method": method,

            "num_molecules": len(df),

            "mean_mse": df[
                "transcriptomic_mse"
            ].mean(),

            "mean_cosine": df[
                "transcriptomic_cosine"
            ].mean(),

            "mean_pearson": df[
                "transcriptomic_pearson"
            ].mean(),

            "mean_centered_cosine": centered.mean(),

            "dose_baseline_cosine": baseline_cosine.mean(),

            "cosine_gain_over_dose": (
                cosine - baseline_cosine
            ).mean(),

            "mean_best_cosine": (
                df.groupby("target_id")[
                    "transcriptomic_cosine"
                ].max().mean()
            ),
        })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False,
    )

    print("\nFinal transcriptomic comparison:")

    print(
        comparison.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()