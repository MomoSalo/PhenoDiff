from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.models.flow_matching import VelocityPredictor
from src.models.conditional_flow_matching import (
    ConditionalVelocityPredictor,
)

from src.preprocessing.tokenizer import MolecularTokenizer

from src.evaluation.molecular_metrics import (
    canonicalize,
    compute_properties,
)

from scripts.evaluate_vae import load_model
from scripts.evaluate_diffusion import decode_latents, evaluate
from scripts.train_conditional_flow_matching import validate


DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/conditional")
CHECKPOINT_PATH = Path(
    "checkpoints/conditional_flow_matching_best.pt"
)

N_TARGETS = 32
SAMPLES_PER_TARGET = 32
NUM_STEPS = 100
BATCH_SIZE = 128
SEED = 42


def load_conditional_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    backbone = VelocityPredictor(
        **checkpoint["backbone_config"]
    )

    model = ConditionalVelocityPredictor(
        backbone=backbone,
        latent_dim=checkpoint["latent_dim"],
        input_dim=checkpoint["input_dim"],
        condition_dim=checkpoint["condition_dim"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    print("Conditional checkpoint:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["val_loss"])

    return model, checkpoint


@torch.no_grad()
def sample_latents(model, noise, condition, method):

    results = []
    dt = 1.0 / NUM_STEPS

    for z, c in tqdm(
        zip(
            noise.split(BATCH_SIZE),
            condition.split(BATCH_SIZE),
        ),
        total=(len(noise) + BATCH_SIZE - 1) // BATCH_SIZE,
        desc=method,
    ):

        z = z.clone()

        def velocity(z, t):

            if method == "unconditional":
                return model.backbone(z, t)

            return model(z, t, c)

        # Heun integration from t=0 to t=1
        for step in range(NUM_STEPS):

            t = torch.full(
                (len(z),),
                step * dt,
                device=z.device,
            )

            v1 = velocity(z, t)

            z_predict = z + dt * v1

            v2 = velocity(
                z_predict,
                t + dt,
            )

            z = z + 0.5 * dt * (v1 + v2)

        results.append(z)

    return torch.cat(results)


def select_targets(test):

    # Select distinct molecules at a common dose
    metadata = pd.DataFrame({
        "SMILES": test["smiles"],
        "dose_normalized": test["condition"][:, -1].numpy(),
    })

    dose = (
        metadata.groupby("dose_normalized")["SMILES"]
        .nunique()
        .idxmax()
    )

    candidates = metadata[
        metadata["dose_normalized"] == dose
    ].drop_duplicates("SMILES")

    n = min(N_TARGETS, len(candidates))

    if n < 2:
        raise ValueError("Not enough distinct test molecules.")

    selected = candidates.sample(
        n=n,
        random_state=SEED,
    )

    return torch.tensor(
        selected.index.to_numpy(),
        dtype=torch.long,
    )


def add_similarity_metrics(df):

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
    )

    def fingerprint(smiles):

        if not isinstance(smiles, str):
            return None

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        return generator.GetFingerprint(mol)

    similarities = []

    for generated, target in zip(
        df["SMILES"],
        df["target_smiles"],
    ):

        fp_generated = fingerprint(generated)
        fp_target = fingerprint(target)

        if fp_generated is None or fp_target is None:
            similarities.append(np.nan)
        else:
            similarities.append(
                DataStructs.TanimotoSimilarity(
                    fp_generated,
                    fp_target,
                )
            )

    df["tanimoto"] = similarities

    df["exact_match"] = (
        df["SMILES"] == df["target_smiles"]
    )

    return {
        "mean_tanimoto": df["tanimoto"].mean(),

        "mean_best_tanimoto": (
            df.groupby("target_id")["tanimoto"]
            .max()
            .fillna(0)
            .mean()
        ),

        "target_recovery_rate": (
            df.groupby("target_id")["exact_match"]
            .any()
            .mean()
        ),
    }


@torch.no_grad()
def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load dataset and models
    data = torch.load(
        DATA_DIR / "lincs/conditional_dataset.pt",
        map_location="cpu",
        weights_only=False,
    )

    test = data["test"]

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vae = load_model(device)

    model, checkpoint = load_conditional_model(device)

    mean = checkpoint["latent_mean"].float().to(device)
    std = checkpoint["latent_std"].float().to(device)

    # -------------------------------------------------
    # 1. Test Flow Matching loss
    # -------------------------------------------------

    test_metrics = validate(
        model,
        test,
        mean,
        std,
        device,
    )

    print("\nTest Flow Matching losses:")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.6f}")

    pd.DataFrame([test_metrics]).to_csv(
        RESULTS_DIR / "test_losses.csv",
        index=False,
    )

    # -------------------------------------------------
    # 2. Select transcriptomic targets
    # -------------------------------------------------

    indices = select_targets(test)

    conditions = test["condition"][indices].float()

    target_smiles = [
        canonicalize(test["smiles"][i])
        for i in indices.tolist()
    ]

    n_targets = len(indices)

    print("\nSelected targets:", n_targets)
    print("Samples per target:", SAMPLES_PER_TARGET)

    # Shuffle targets without changing dose
    permutation = torch.roll(
        torch.arange(n_targets),
        shifts=1,
    )

    shuffled_conditions = conditions[permutation]

    conditions = conditions.repeat_interleave(
        SAMPLES_PER_TARGET,
        dim=0,
    ).to(device)

    shuffled_conditions = (
        shuffled_conditions.repeat_interleave(
            SAMPLES_PER_TARGET,
            dim=0,
        ).to(device)
    )

    n_samples = len(conditions)

    # Same initial noise for all three methods
    torch.manual_seed(SEED)

    noise = torch.randn(
        n_samples,
        checkpoint["latent_dim"],
        device=device,
    )

    # -------------------------------------------------
    # 3. Chemical references
    # -------------------------------------------------

    training_smiles = pd.read_csv(
        DATA_DIR / "train.csv"
    )["SMILES"]

    moses_reference = {
        canonicalize(s)
        for s in tqdm(
            training_smiles,
            desc="Canonicalizing MOSES",
        )
    }

    moses_reference.discard(None)

    lincs_reference = {
        canonicalize(s)
        for s in data["train"]["smiles"]
    }

    lincs_reference.discard(None)

    training_reference = moses_reference | lincs_reference

    test_reference = {
        canonicalize(s)
        for s in test["smiles"]
    }

    test_reference.discard(None)

    print(
        "LINCS test molecules already seen in MOSES:",
        len(test_reference & moses_reference),
        "/",
        len(test_reference),
    )

    reference_properties = pd.DataFrame([
        compute_properties(s)
        for s in sorted(test_reference)
    ])

    # -------------------------------------------------
    # 4. Generate molecules
    # -------------------------------------------------

    methods = {
        "conditional": conditions,
        "unconditional": conditions,
        "shuffled": shuffled_conditions,
    }

    results = []

    for method, condition in methods.items():

        print("\nEvaluating:", method)

        z_normalized = sample_latents(
            model,
            noise,
            condition,
            method,
        )

        # Undo latent normalization
        z = z_normalized * std + mean

        # Decode into molecules
        torch.manual_seed(SEED)

        df = decode_latents(
            vae,
            tokenizer,
            z,
        )

        df["target_id"] = np.repeat(
            indices.numpy(),
            SAMPLES_PER_TARGET,
        )

        df["target_smiles"] = np.repeat(
            target_smiles,
            SAMPLES_PER_TARGET,
        )

        if method == "shuffled":

            df["condition_source"] = np.repeat(
                [target_smiles[i] for i in permutation.tolist()],
                SAMPLES_PER_TARGET,
            )

        elif method == "conditional":

            df["condition_source"] = df["target_smiles"]

        else:

            df["condition_source"] = None

        # Chemical metrics
        metrics = evaluate(
            df,
            training_reference,
            reference_properties,
        )

        # Target similarity metrics
        similarity = add_similarity_metrics(df)

        results.append({
            "method": method,
            **metrics,
            **similarity,
        })

        df.to_csv(
            RESULTS_DIR / f"{method}_molecules.csv",
            index=False,
        )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False,
    )

    print("\nFinal comparison:")

    print(
        comparison[[
            "method",
            "validity",
            "uniqueness",
            "novelty",
            "QED_mean",
            "QED_wasserstein",
            "mean_tanimoto",
            "mean_best_tanimoto",
            "target_recovery_rate",
        ]].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()