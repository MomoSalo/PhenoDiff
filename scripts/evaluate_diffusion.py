from pathlib import Path

import torch
import pandas as pd

from tqdm import tqdm
from scipy.stats import wasserstein_distance

from src.models.diffusion import (
    NoisePredictor,
    GaussianDiffusion
)

from src.preprocessing.tokenizer import MolecularTokenizer

from src.evaluation.molecular_metrics import (
    canonicalize,
    compute_properties
)

from scripts.evaluate_vae import load_model, decode_safely


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"

N_SAMPLES = 2000
BATCH_SIZE = 128

PROPERTIES = [
    "MolWt",
    "LogP",
    "QED",
    "NumAtoms",
    "NumRotatableBonds"
]


def load_diffusion(device):

    checkpoint = torch.load(
        ROOT / "checkpoints/diffusion_best.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = NoisePredictor(
        **config["model"]
    )

    diffusion = GaussianDiffusion(
        model=model,
        **config["diffusion"]
    ).to(device)

    diffusion.load_state_dict(
        checkpoint["model_state_dict"]
    )

    diffusion.eval()

    print("DDPM checkpoint:", checkpoint["epoch"])

    return (
        diffusion,
        checkpoint["mean"].to(device),
        checkpoint["std"].to(device)
    )


@torch.no_grad()
def generate_latents(
    method,
    diffusion,
    latent_data,
    mean,
    std,
    device
):

    mu = latent_data["train"]["mu"]
    logvar = latent_data["train"]["logvar"]

    latent_dim = mu.size(1)

    if method == "standard_gaussian":

        return torch.randn(
            N_SAMPLES,
            latent_dim,
            device=device
        )

    if method == "fitted_gaussian":

        # Full aggregate posterior covariance
        center = mu.double().mean(dim=0)

        centered = mu.double() - center

        covariance = (
            centered.T @ centered / len(mu)
            + torch.diag(
                logvar.double().exp().mean(dim=0)
            )
        )

        covariance += (
            1e-6 * torch.eye(
                latent_dim,
                dtype=torch.float64
            )
        )

        L = torch.linalg.cholesky(covariance)

        noise = torch.randn(
            N_SAMPLES,
            latent_dim,
            dtype=torch.float64
        )

        z = center + noise @ L.T

        return z.float().to(device)

    if method == "empirical_posterior":

        indices = torch.randint(
            0,
            len(mu),
            (N_SAMPLES,)
        )

        selected_mu = mu[indices]
        selected_logvar = logvar[indices]

        z = selected_mu + torch.exp(
            0.5 * selected_logvar
        ) * torch.randn_like(selected_mu)

        return z.to(device)

    if method == "ddpm":

        samples = []

        for start in tqdm(
            range(0, N_SAMPLES, BATCH_SIZE),
            desc="Reverse diffusion"
        ):

            n = min(
                BATCH_SIZE,
                N_SAMPLES - start
            )

            normalized_z = diffusion.sample(n)

            # Undo normalization
            z = normalized_z * std + mean

            samples.append(z)

        return torch.cat(samples, dim=0)

    raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def decode_latents(vae, tokenizer, latents):

    records = []

    for batch in latents.split(BATCH_SIZE):

        sequences = vae.generate(
            z=batch,
            eos_id=tokenizer.eos_id,
            max_length=tokenizer.max_length,
            temperature=1.0,
            greedy=False
        )

        for sequence in sequences.cpu():

            smiles = canonicalize(
                decode_safely(tokenizer, sequence)
            )

            terminated = bool(
                (sequence == tokenizer.eos_id).any()
            )

            record = {
                "SMILES": smiles,
                "valid": smiles is not None,
                "terminated": terminated
            }

            if smiles is not None:

                record.update(
                    compute_properties(smiles)
                )

            records.append(record)

    return pd.DataFrame(records)


def evaluate(df, training_reference, reference_properties):

    valid = df.loc[df["valid"], "SMILES"]

    unique = set(valid)

    novel = unique - training_reference

    metrics = {
        "validity": len(valid) / len(df),

        "uniqueness": (
            len(unique) / max(len(valid), 1)
        ),

        "novelty": (
            len(novel) / max(len(unique), 1)
        ),

        "eos_rate": df["terminated"].mean()
    }

    for prop in PROPERTIES:

        values = (
            df.loc[df["valid"], prop].dropna()
            if prop in df.columns
            else pd.Series(dtype=float)
        )

        metrics[f"{prop}_mean"] = values.mean()
        metrics[f"{prop}_std"] = values.std()

        metrics[f"{prop}_wasserstein"] = (
            wasserstein_distance(
                values,
                reference_properties[prop]
            )
            if len(values) > 0
            else float("nan")
        )

    return metrics


def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vae = load_model(device)

    diffusion, mean, std = load_diffusion(device)

    latent_data = torch.load(
        DATA_DIR / "latents.pt",
        map_location="cpu",
        weights_only=True
    )

    # Reference for novelty
    train_smiles = pd.read_csv(
        DATA_DIR / "train.csv"
    )["SMILES"]

    training_reference = {
        canonicalize(s)
        for s in tqdm(
            train_smiles,
            desc="Canonicalizing training molecules"
        )
    }

    training_reference.discard(None)

    # Reference for property distributions
    val_smiles = pd.read_csv(
        DATA_DIR / "val.csv"
    )["SMILES"].sample(
        N_SAMPLES,
        random_state=42
    )

    reference_properties = pd.DataFrame([
        compute_properties(s)
        for s in val_smiles
    ])

    reference_properties.to_csv(
        RESULTS_DIR / "reference_properties.csv",
        index=False
    )

    methods = [
        "standard_gaussian",
        "fitted_gaussian",
        "empirical_posterior",
        "ddpm"
    ]

    results = []

    for method in methods:

        torch.manual_seed(42)

        print(f"\nEvaluating: {method}")

        latents = generate_latents(
            method,
            diffusion,
            latent_data,
            mean,
            std,
            device
        )

        df = decode_latents(
            vae,
            tokenizer,
            latents
        )

        df.to_csv(
            RESULTS_DIR / f"{method}_molecules.csv",
            index=False
        )

        metrics = evaluate(
            df,
            training_reference,
            reference_properties
        )

        results.append({
            "method": method,
            **metrics
        })

        print("Validity:", metrics["validity"])
        print("Uniqueness:", metrics["uniqueness"])
        print("Novelty:", metrics["novelty"])
        print("Mean QED:", metrics["QED_mean"])

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "generation_comparison.csv",
        index=False
    )

    print("\nGeneration comparison:")

    print(comparison[[
        "method",
        "validity",
        "uniqueness",
        "novelty",
        "eos_rate",
        "QED_mean",
        "QED_wasserstein"
    ]].to_string(index=False))

    print("\nReference molecular properties:")
    print(reference_properties.mean())


if __name__ == "__main__":
    main()