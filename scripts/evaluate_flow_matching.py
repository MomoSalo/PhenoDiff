from pathlib import Path

import torch
import pandas as pd

from tqdm import tqdm

from src.models.flow_matching import (
    VelocityPredictor,
    FlowMatching
)

from src.preprocessing.tokenizer import MolecularTokenizer
from src.evaluation.molecular_metrics import canonicalize

from scripts.evaluate_vae import load_model
from scripts.evaluate_diffusion import (
    decode_latents,
    evaluate
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

N_SAMPLES = 2000
BATCH_SIZE = 128


def load_flow_matching(device):

    checkpoint = torch.load(
        CHECKPOINT_DIR / "flow_matching_best.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    predictor = VelocityPredictor(
        **config["model"]
    )

    model = FlowMatching(predictor).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Flow Matching checkpoint:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["val_loss"])

    return (
        model,
        checkpoint["mean"].to(device),
        checkpoint["std"].to(device),
        config["sampling"]["num_steps"]
    )


@torch.no_grad()
def main():

    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Load tokenizer and models
    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vae = load_model(device)

    flow, mean, std, num_steps = load_flow_matching(
        device
    )

    # Load training molecules for novelty evaluation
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

    # Use the same reference as DDPM
    reference_properties = pd.read_csv(
        RESULTS_DIR / "reference_properties.csv"
    )

    # Generate latent representations
    torch.manual_seed(42)

    latents = []

    for start in tqdm(
        range(0, N_SAMPLES, BATCH_SIZE),
        desc="Flow Matching sampling"
    ):

        n = min(
            BATCH_SIZE,
            N_SAMPLES - start
        )

        z_normalized = flow.sample(
            n_samples=n,
            num_steps=num_steps
        )

        # Undo latent normalization
        z = z_normalized * std + mean

        latents.append(z)

    latents = torch.cat(latents, dim=0)

    print("Generated latents:", latents.shape)

    # Decode latent vectors into molecules
    df = decode_latents(
        vae,
        tokenizer,
        latents
    )

    df.to_csv(
        RESULTS_DIR / "flow_matching_molecules.csv",
        index=False
    )

    # Compute metrics
    metrics = evaluate(
        df,
        training_reference,
        reference_properties
    )

    fm_results = pd.DataFrame([{
        "method": "flow_matching",
        **metrics
    }])

    fm_results.to_csv(
        RESULTS_DIR / "flow_matching_metrics.csv",
        index=False
    )

    # Load previous DDPM V2 results
    comparison = pd.read_csv(
        RESULTS_DIR / "generation_comparison.csv"
    )

    comparison["method"] = comparison["method"].replace(
        {"ddpm": "ddpm_v2"}
    )

    # Recover archived DDPM V1 results
    v1_path = (
        RESULTS_DIR / "ddpm_v1/generation_comparison.csv"
    )

    if v1_path.exists():

        v1 = pd.read_csv(v1_path)

        v1 = v1[v1["method"] == "ddpm"].copy()
        v1["method"] = "ddpm_v1"

        comparison = pd.concat(
            [comparison, v1],
            ignore_index=True
        )

    else:
        print("Archived DDPM V1 results not found.")

    # Add Flow Matching
    comparison = pd.concat(
        [comparison, fm_results],
        ignore_index=True
    )

    comparison.to_csv(
        RESULTS_DIR / "all_models_comparison.csv",
        index=False
    )

    print("\nFinal comparison:")

    print(comparison[[
        "method",
        "validity",
        "uniqueness",
        "novelty",
        "eos_rate",
        "QED_mean",
        "QED_wasserstein"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()