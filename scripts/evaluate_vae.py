from pathlib import Path

import torch
import pandas as pd

from tqdm import tqdm
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

from src.models.vae import MolecularVAE

from src.preprocessing.dataset import MolecularDataset
from src.preprocessing.tokenizer import MolecularTokenizer

from src.evaluation.molecular_metrics import (
    canonicalize,
    generation_metrics,
    compute_properties
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_PATH = ROOT / "checkpoints/vae_best.pt"

N_RECONSTRUCTION = 2000
N_GENERATION = 2000
BATCH_SIZE = 128

RDLogger.DisableLog("rdApp.error")


def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model = MolecularVAE(
        **checkpoint["model_kwargs"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])

    return model


def decode_safely(tokenizer, ids):

    try:
        return tokenizer.decode(ids)

    except Exception:
        return None


@torch.no_grad()
def evaluate_reconstruction(
    model,
    tokenizer,
    device
):

    dataset = MolecularDataset(
        DATA_DIR / "val.npy"
    )

    indices = torch.randperm(
        len(dataset)
    )[:N_RECONSTRUCTION]

    records = []

    for idx in tqdm(
        indices.split(BATCH_SIZE),
        desc="Reconstruction"
    ):

        batch = dataset.data[idx].to(device)

        mu, logvar = model.encode(batch)

        generated = model.generate(
            z=mu,
            eos_id=tokenizer.eos_id,
            max_length=tokenizer.max_length,
            greedy=True
        )

        for original, reconstructed in zip(
            batch.cpu(),
            generated.cpu()
        ):

            original_smiles = canonicalize(
                decode_safely(tokenizer, original)
            )

            reconstructed_smiles = canonicalize(
                decode_safely(tokenizer, reconstructed)
            )

            terminated = bool(
                (reconstructed == tokenizer.eos_id).any()
            )

            records.append({
                "original": original_smiles,
                "reconstructed": reconstructed_smiles,
                "valid": reconstructed_smiles is not None,
                "terminated": terminated,
                "correct": (
                    original_smiles is not None
                    and original_smiles == reconstructed_smiles
                )
            })

    df = pd.DataFrame(records)

    df.to_csv(
        RESULTS_DIR / "vae_reconstruction.csv",
        index=False
    )

    print("\nReconstruction results:")
    print(f"Validity: {df['valid'].mean():.2%}")
    print(f"EOS rate: {df['terminated'].mean():.2%}")
    print(f"Exact molecule accuracy: {df['correct'].mean():.2%}")


@torch.no_grad()
def evaluate_generation(
    model,
    tokenizer,
    device
):

    generated_smiles = []
    terminated = []

    for start in tqdm(
        range(0, N_GENERATION, BATCH_SIZE),
        desc="Generation"
    ):

        n = min(
            BATCH_SIZE,
            N_GENERATION - start
        )

        # Sample directly from Gaussian prior
        z = torch.randn(
            n,
            model.latent_dim,
            device=device
        )

        tokens = model.generate(
            z=z,
            eos_id=tokenizer.eos_id,
            max_length=tokenizer.max_length,
            temperature=1.0
        )

        for sequence in tokens.cpu():

            smiles = decode_safely(
                tokenizer,
                sequence
            )

            generated_smiles.append(smiles)

            terminated.append(bool(
                (sequence == tokenizer.eos_id).any()
            ))

    training_smiles = pd.read_csv(
        DATA_DIR / "train.csv"
    )["SMILES"]

    metrics = generation_metrics(
        generated_smiles,
        training_smiles
    )

    print("\nGeneration results:")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.2%}")
        else:
            print(f"{name}: {value}")

    print(
        f"EOS rate: {sum(terminated) / len(terminated):.2%}"
    )

    records = []

    for smiles, eos in zip(
        generated_smiles,
        terminated
    ):

        canonical = canonicalize(smiles)

        record = {
            "SMILES": canonical,
            "valid": canonical is not None,
            "terminated": eos
        }

        if canonical is not None:
            record.update(
                compute_properties(canonical)
            )

        records.append(record)

    df = pd.DataFrame(records)

    df.to_csv(
        RESULTS_DIR / "vae_generated_molecules.csv",
        index=False
    )

    valid_smiles = (
        df.loc[df["valid"], "SMILES"]
        .drop_duplicates()
        .head(12)
        .tolist()
    )

    if valid_smiles:

        molecules = [
            Chem.MolFromSmiles(s)
            for s in valid_smiles
        ]

        image = Draw.MolsToGridImage(
            molecules,
            molsPerRow=4,
            subImgSize=(250, 250)
        )

        image.save(
            RESULTS_DIR / "vae_generated_molecules.png"
        )

    if df["valid"].any():

        print("\nGenerated molecular properties:")

        print(
            df.loc[df["valid"], [
                "MolWt",
                "LogP",
                "QED",
                "NumAtoms",
                "NumRotatableBonds"
            ]].describe()
        )


def main():

    torch.manual_seed(42)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    model = load_model(device)

    evaluate_reconstruction(
        model, tokenizer, device
    )

    evaluate_generation(
        model, tokenizer, device
    )


if __name__ == "__main__":
    main()