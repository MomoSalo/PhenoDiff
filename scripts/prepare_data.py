from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import selfies as sf

from tqdm import tqdm

from src.preprocessing.tokenizer import MolecularTokenizer


ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data/raw/moses.csv"
OUTPUT_DIR = ROOT / "data/processed"

SEED = 42

N_TRAIN = 100_000
N_VAL = 10_000
N_TEST = 5_000
N_SCAFFOLD = 5_000


def create_splits(df):

    train_pool = (
        df.loc[df["SPLIT"] == "train", "SMILES"]
        .dropna()
        .drop_duplicates()
    )

    train_pool = train_pool.sample(
        N_TRAIN + N_VAL,
        random_state=SEED
    ).tolist()

    test = (
        df.loc[df["SPLIT"] == "test", "SMILES"]
        .dropna()
        .drop_duplicates()
        .sample(N_TEST, random_state=SEED)
        .tolist()
    )

    scaffold = (
        df.loc[df["SPLIT"] == "test_scaffolds", "SMILES"]
        .dropna()
        .drop_duplicates()
        .sample(N_SCAFFOLD, random_state=SEED)
        .tolist()
    )

    return {
        "train": train_pool[:N_TRAIN],
        "val": train_pool[N_TRAIN:],
        "test": test,
        "test_scaffolds": scaffold
    }


def tokenize_molecules(smiles_list, split):

    records = []
    failed = 0

    for smiles in tqdm(
        smiles_list,
        desc=f"Tokenizing {split}"
    ):
        try:
            tokens = MolecularTokenizer.tokenize(smiles)

            if not tokens:
                failed += 1
                continue

            records.append((smiles, tokens))

        except sf.EncoderError:
            failed += 1

    print(f"{split}: SELFIES conversion failures = {failed}")

    return records


def save_split(records, tokenizer, split):

    encoded = []
    valid_smiles = []
    rejected = Counter()

    for smiles, tokens in tqdm(
        records,
        desc=f"Encoding {split}"
    ):
        try:
            ids = tokenizer.encode(tokens)

            encoded.append(ids)
            valid_smiles.append(smiles)

        except ValueError as error:
            rejected[str(error)] += 1

    if not encoded:
        raise RuntimeError(f"No valid molecules in {split}")

    array = np.asarray(encoded, dtype=np.int64)

    np.save(
        OUTPUT_DIR / f"{split}.npy",
        array
    )

    pd.DataFrame({
        "SMILES": valid_smiles
    }).to_csv(
        OUTPUT_DIR / f"{split}.csv",
        index=False
    )

    print(f"\n{split} shape: {array.shape}")
    print(f"Rejected: {dict(rejected)}")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    splits = create_splits(df)

    records = {}

    for split, smiles_list in splits.items():

        records[split] = tokenize_molecules(
            smiles_list,
            split
        )

    # Build vocabulary using training data only
    tokenizer = MolecularTokenizer()

    train_sequences = [
        tokens
        for _, tokens in records["train"]
    ]

    tokenizer.fit(train_sequences)

    tokenizer.save(
        OUTPUT_DIR / "vocab.json"
    )

    print("\nVocabulary size:", tokenizer.vocab_size)
    print("Maximum length:", tokenizer.max_length)

    for split, split_records in records.items():

        save_split(
            split_records,
            tokenizer,
            split
        )

    # Verify encoding and decoding
    smiles, tokens = records["train"][0]

    encoded = tokenizer.encode(tokens)
    decoded = tokenizer.decode(encoded)

    print("\nExample:")
    print("Original SMILES:", smiles)
    print("SELFIES:", "".join(tokens))
    print("Encoded:", encoded)
    print("Decoded SMILES:", decoded)

    print("\nPreprocessing completed!")


if __name__ == "__main__":
    main()