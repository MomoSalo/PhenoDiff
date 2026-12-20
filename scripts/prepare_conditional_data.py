from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from src.preprocessing.tokenizer import MolecularTokenizer
from src.evaluation.molecular_metrics import canonicalize
from scripts.evaluate_vae import load_model, decode_safely


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
LINCS_DIR = DATA_DIR / "lincs"

SEED = 42
BATCH_SIZE = 128


@torch.no_grad()
def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # 1. Load paired data
    metadata = pd.read_csv(
        LINCS_DIR / "paired_metadata.csv"
    )

    expression = np.load(
        LINCS_DIR / "expression.npy"
    )

    genes = pd.read_csv(
        LINCS_DIR / "gene_ids.csv",
        dtype=str
    )

    assert expression.shape == (len(metadata), 978)
    assert len(genes) == 978
    assert np.isfinite(expression).all()

    print("Expression shape:", expression.shape)
    print("Number of experiments:", len(metadata))

    # 2. Load frozen VAE and tokenizer
    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vae = load_model(device)
    vae.requires_grad_(False)
    vae.eval()

    # 3. Identify unique molecules
    unique_smiles, inverse = np.unique(
        metadata["SMILES"].to_numpy(dtype=str),
        return_inverse=True
    )

    n_molecules = len(unique_smiles)

    print("Unique molecules:", n_molecules)

    if n_molecules < 10:
        raise ValueError("Too few unique molecules")

    # 4. Split by molecule, not by experiment
    rng = np.random.default_rng(SEED)

    permutation = rng.permutation(n_molecules)

    n_train = int(0.8 * n_molecules)
    n_val = int(0.1 * n_molecules)

    molecule_splits = np.full(
        n_molecules,
        "test",
        dtype=object
    )

    molecule_splits[permutation[:n_train]] = "train"

    molecule_splits[
        permutation[n_train:n_train + n_val]
    ] = "val"

    metadata["split"] = molecule_splits[inverse]

    # 5. Tokenize each unique molecule
    encoded = []

    for smiles in tqdm(
        unique_smiles,
        desc="Tokenizing molecules"
    ):

        tokens = tokenizer.tokenize(smiles)
        ids = tokenizer.encode(tokens)

        encoded.append(ids)

    tokens = torch.tensor(
        encoded,
        dtype=torch.long
    )

    # 6. Extract VAE posterior parameters
    means = []
    logvars = []

    for batch in tqdm(
        tokens.split(BATCH_SIZE),
        desc="Encoding LINCS molecules"
    ):

        batch = batch.to(device)

        mu, logvar = vae.encode(batch)

        means.append(mu.cpu())
        logvars.append(logvar.cpu())

    unique_mu = torch.cat(means, dim=0)
    unique_logvar = torch.cat(logvars, dim=0)

    print("Unique latent shape:", unique_mu.shape)

    # Expand molecular representations to experiments
    inverse_tensor = torch.from_numpy(inverse).long()

    mu = unique_mu[inverse_tensor]
    logvar = unique_logvar[inverse_tensor]

    # 7. Check out-of-distribution reconstruction
    # Validation molecules only
    val_molecules = np.flatnonzero(
        molecule_splits == "val"
    )

    correct = 0

    for idx in val_molecules:

        z = unique_mu[idx:idx + 1].to(device)

        generated = vae.generate(
            z=z,
            eos_id=tokenizer.eos_id,
            max_length=tokenizer.max_length,
            greedy=True
        )

        reconstructed = canonicalize(
            decode_safely(
                tokenizer,
                generated[0].cpu()
            )
        )

        correct += (
            reconstructed == unique_smiles[idx]
        )

    print(
        "\nLINCS validation reconstruction:",
        f"{correct / len(val_molecules):.2%}"
    )

    # 8. Build conditioning vectors
    gene_expression = torch.from_numpy(
        expression
    ).float()

    doses = torch.tensor(
        metadata["dose_um"].to_numpy(),
        dtype=torch.float32
    ).unsqueeze(1)

    assert torch.isfinite(doses).all()
    assert (doses > 0).all()

    log_doses = torch.log10(doses)

    condition = torch.cat(
        [gene_expression, log_doses],
        dim=1
    )

    # 9. Normalize conditions using training data only
    train_indices = torch.from_numpy(
        np.flatnonzero(metadata["split"] == "train")
    ).long()

    condition_mean = condition[train_indices].mean(dim=0)

    condition_std = condition[train_indices].std(
        dim=0,
        unbiased=False
    ).clamp_min(1e-6)

    condition = (
        condition - condition_mean
    ) / condition_std

    print("\nCondition shape:", condition.shape)

    # 10. Reuse latent normalization from MOSES
    moses_latents = torch.load(
        DATA_DIR / "latents.pt",
        map_location="cpu",
        weights_only=True
    )

    dataset = {
        "latent_mean": moses_latents["mean"],
        "latent_std": moses_latents["std"],
        "condition_mean": condition_mean,
        "condition_std": condition_std,
        "gene_ids": genes["gene_id"].tolist()
    }

    # 11. Construct final datasets
    for split in ["train", "val", "test"]:

        idx = torch.from_numpy(
            np.flatnonzero(metadata["split"] == split)
        ).long()

        dataset[split] = {
            "mu": mu[idx],
            "logvar": logvar[idx],
            "condition": condition[idx],
            "smiles": metadata.iloc[
                idx.numpy()
            ]["SMILES"].tolist()
        }

        print(f"\n{split.upper()}:")
        print("Experiments:", len(idx))
        print(
            "Unique molecules:",
            metadata.iloc[idx.numpy()]["SMILES"].nunique()
        )
        print("Latents:", mu[idx].shape)
        print("Conditions:", condition[idx].shape)

    # 12. Save processed conditional dataset
    torch.save(
        dataset,
        LINCS_DIR / "conditional_dataset.pt"
    )

    metadata.to_csv(
        LINCS_DIR / "conditional_metadata.csv",
        index=False
    )

    print("\nConditional dataset saved!")


if __name__ == "__main__":
    main()