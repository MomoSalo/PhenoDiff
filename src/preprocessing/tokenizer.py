import json
from pathlib import Path

import selfies as sf


class MolecularTokenizer:

    PAD = "<PAD>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self.max_length = None

    @staticmethod
    def tokenize(smiles):
        selfies = sf.encoder(smiles)
        return list(sf.split_selfies(selfies))

    def fit(self, sequences):

        alphabet = set()

        for tokens in sequences:
            alphabet.update(tokens)

        vocabulary = [
            self.PAD,
            self.BOS,
            self.EOS
        ] + sorted(alphabet)

        self.token_to_id = {
            token: idx
            for idx, token in enumerate(vocabulary)
        }

        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()
        }

        # Account for BOS and EOS
        self.max_length = max(map(len, sequences)) + 2

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    @property
    def pad_id(self):
        return self.token_to_id[self.PAD]

    @property
    def bos_id(self):
        return self.token_to_id[self.BOS]

    @property
    def eos_id(self):
        return self.token_to_id[self.EOS]

    def encode(self, tokens):

        if len(tokens) + 2 > self.max_length:
            raise ValueError("Sequence too long")

        if any(t not in self.token_to_id for t in tokens):
            raise ValueError("Unknown token")

        ids = (
            [self.bos_id]
            + [self.token_to_id[t] for t in tokens]
            + [self.eos_id]
        )

        padding = self.max_length - len(ids)

        ids += [self.pad_id] * padding

        return ids

    def decode(self, ids):

        tokens = []

        for idx in ids:

            idx = int(idx)

            if idx == self.eos_id:
                break

            if idx in [self.pad_id, self.bos_id]:
                continue

            tokens.append(self.id_to_token[idx])

        selfies = "".join(tokens)

        return sf.decoder(selfies)

    def save(self, path):

        metadata = {
            "token_to_id": self.token_to_id,
            "max_length": self.max_length
        }

        Path(path).write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, path):

        metadata = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        tokenizer = cls()

        tokenizer.token_to_id = metadata["token_to_id"]

        tokenizer.id_to_token = {
            idx: token
            for token, idx in tokenizer.token_to_id.items()
        }

        tokenizer.max_length = metadata["max_length"]

        return tokenizer