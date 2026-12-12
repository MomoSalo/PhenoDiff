from pathlib import Path

from torch.utils.data import DataLoader

from src.preprocessing.dataset import MolecularDataset
from src.preprocessing.tokenizer import MolecularTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"


def main():

    tokenizer = MolecularTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    dataset = MolecularDataset(
        DATA_DIR / "train.npy"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    batch = next(iter(dataloader))

    print("Dataset size:", len(dataset))
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Sequence length:", tokenizer.max_length)
    print("Batch shape:", batch.shape)
    print("Data type:", batch.dtype)

    print("\nFirst molecule:")
    print("Tokens:", batch[0])
    print("SMILES:", tokenizer.decode(batch[0]))

    decoder_input = batch[:, :-1]
    decoder_target = batch[:, 1:]

    print("\nDecoder input:", decoder_input.shape)
    print("Decoder target:", decoder_target.shape)


if __name__ == "__main__":
    main()
    