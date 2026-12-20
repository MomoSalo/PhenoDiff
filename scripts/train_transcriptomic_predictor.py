from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import joblib

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge


DATA_PATH = Path(
    "data/processed/lincs/forward_dataset.pt"
)

SAVE_PATH = Path(
    "checkpoints/transcriptomic_predictor_extended.joblib"
)

RESULTS_DIR = Path(
    "results/transcriptomic_predictor_extended"
)

FP_SIZE = 2048
FP_RADIUS = 2

ALPHAS = [100.0, 1000.0, 3000.0, 10000.0, 30000.0]


# ----------------------------------------
# Molecular representation
# ----------------------------------------

fingerprint_generator = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_SIZE,
    )
)


@lru_cache(maxsize=10000)
def molecular_fingerprint(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    return fingerprint_generator.GetFingerprintAsNumPy(
        mol
    ).astype(np.float32)


def build_features(smiles, normalized_dose):

    fingerprints = np.stack([
        molecular_fingerprint(s)
        for s in smiles
    ])

    dose = np.asarray(
        normalized_dose,
        dtype=np.float32,
    ).reshape(-1, 1)

    dose_features = np.concatenate(
        [dose, dose ** 2],
        axis=1,
    )

    features = np.concatenate(
        [fingerprints, dose_features],
        axis=1,
    )

    return features


def prepare_split(split):

    condition = split["condition"].cpu().numpy()

    # First 978 dimensions: gene expression
    y = condition[:, :-1].astype(np.float32)

    # Last dimension: normalized log-dose
    dose = condition[:, -1]

    X = build_features(
        split["smiles"],
        dose,
    )

    return X, y


# ----------------------------------------
# Evaluation metrics
# ----------------------------------------

def row_cosine_similarity(a, b):

    numerator = np.sum(a * b, axis=1)

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )


def evaluate_predictions(
    y_true,
    y_pred,
    gene_mean,
    gene_std,
):

    mse_normalized = np.mean(
        (y_true - y_pred) ** 2
    )

    # Return to original LINCS signature scale
    true_raw = y_true * gene_std + gene_mean
    pred_raw = y_pred * gene_std + gene_mean

    mse_raw = np.mean(
        (true_raw - pred_raw) ** 2
    )

    cosine = row_cosine_similarity(
        true_raw,
        pred_raw,
    ).mean()

    # Pearson correlation across genes
    true_centered = (
        true_raw
        - true_raw.mean(axis=1, keepdims=True)
    )

    pred_centered = (
        pred_raw
        - pred_raw.mean(axis=1, keepdims=True)
    )

    pearson = row_cosine_similarity(
        true_centered,
        pred_centered,
    ).mean()

    # Remove the average training signature
    centered_cosine = row_cosine_similarity(
        true_raw - gene_mean,
        pred_raw - gene_mean,
    ).mean()

    return {
        "mse_normalized": float(mse_normalized),
        "mse_raw": float(mse_raw),
        "pearson": float(pearson),
        "cosine": float(cosine),
        "centered_cosine": float(centered_cosine),
    }


# ----------------------------------------
# Model selection
# ----------------------------------------

def train_ridge(
    X_train,
    y_train,
    X_val,
    y_val,
    name,
):

    best_model = None
    best_alpha = None
    best_loss = float("inf")

    for alpha in ALPHAS:

        model = Ridge(
            alpha=alpha,
            solver="cholesky",
        )

        model.fit(X_train, y_train)

        prediction = model.predict(X_val)

        loss = np.mean(
            (prediction - y_val) ** 2
        )

        print(
            f"{name} | Alpha: {alpha:7.1f} "
            f"| Val MSE: {loss:.6f}"
        )

        if loss < best_loss:

            best_loss = loss
            best_model = model
            best_alpha = alpha

    return best_model, best_alpha


# ----------------------------------------
# Main
# ----------------------------------------

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SAVE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False,
    )

    X_train, y_train = prepare_split(data["train"])
    X_val, y_val = prepare_split(data["val"])
    X_test, y_test = prepare_split(data["test"])

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)

    condition_mean = (
        data["condition_mean"].cpu().numpy().reshape(-1)
    )

    condition_std = (
        data["condition_std"].cpu().numpy().reshape(-1)
    )

    gene_mean = condition_mean[:-1]
    gene_std = condition_std[:-1]

    # Molecular predictor
    print("\nTraining molecular predictor:")

    model, best_alpha = train_ridge(
        X_train,
        y_train,
        X_val,
        y_val,
        name="Morgan Ridge",
    )

    # Dose-only baseline
    print("\nTraining dose-only baseline:")

    dose_model, dose_alpha = train_ridge(
        X_train[:, -2:],
        y_train,
        X_val[:, -2:],
        y_val,
        name="Dose-only Ridge",
    )

    mean_signature = y_train.mean(axis=0)

    results = []

    for split_name, X, y in [
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:

        predictions = {
            "mean_signature": np.tile(
                mean_signature,
                (len(y), 1),
            ),

            "dose_only": dose_model.predict(
                X[:, -2:]
            ),

            "morgan_ridge": model.predict(X),
        }

        for method, prediction in predictions.items():

            metrics = evaluate_predictions(
                y,
                prediction,
                gene_mean,
                gene_std,
            )

            results.append({
                "split": split_name,
                "method": method,
                **metrics,
            })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False,
    )

    print("\nFinal comparison:")

    print(
        comparison.round(4).to_string(index=False)
    )

    joblib.dump(
        {
            "model": model,
            "dose_model": dose_model,
            "alpha": best_alpha,
            "dose_alpha": dose_alpha,
            "condition_mean": condition_mean,
            "condition_std": condition_std,
            "gene_ids": data["gene_ids"],
            "fingerprint_size": FP_SIZE,
            "fingerprint_radius": FP_RADIUS,
        },
        SAVE_PATH,
    )

    print("\nBest alpha:", best_alpha)
    print("Saved predictor:", SAVE_PATH)


if __name__ == "__main__":
    main()