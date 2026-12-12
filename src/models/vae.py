import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import pack_padded_sequence


class MolecularVAE(nn.Module):

    def __init__(
        self,
        vocab_size,
        pad_id=0,
        bos_id=1,
        embedding_dim=128,
        hidden_dim=256,
        latent_dim=64,
        word_dropout=0.15
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.latent_dim = latent_dim
        self.word_dropout = word_dropout

        # Embedding
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id
        )

        # Encoder
        self.encoder = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # Latent distribution
        self.fc_mu = nn.Linear(
            2 * hidden_dim,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            2 * hidden_dim,
            latent_dim
        )

        # Initialize decoder hidden state from z
        self.latent_to_hidden = nn.Linear(
            latent_dim,
            hidden_dim
        )

        # Decoder
        self.decoder = nn.GRU(
            input_size=embedding_dim + latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Vocabulary prediction
        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def encode(self, x):

        embedded = self.embedding(x)

        lengths = (x != self.pad_id).sum(dim=1)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.encoder(packed)

        # Combine forward and backward hidden states
        hidden = torch.cat(
            [hidden[-2], hidden[-1]],
            dim=-1
        )

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        z = mu + std * epsilon

        return z

    def decode(self, decoder_input, z):

        embedded = self.embedding(decoder_input)

        # Randomly mask some decoder input embeddings
        if self.training and self.word_dropout > 0:

            mask = (
                torch.rand(
                    decoder_input.shape,
                    device=decoder_input.device
                ) < self.word_dropout
            )

            mask = (
                mask
                & (decoder_input != self.pad_id)
                & (decoder_input != self.bos_id)
            )

            embedded = embedded.masked_fill(
                mask.unsqueeze(-1),
                0.0
            )

        sequence_length = decoder_input.size(1)

        # Provide z at every decoding step
        z_expanded = z.unsqueeze(1).expand(
            -1,
            sequence_length,
            -1
        )

        decoder_features = torch.cat(
            [embedded, z_expanded],
            dim=-1
        )

        hidden = torch.tanh(
            self.latent_to_hidden(z)
        ).unsqueeze(0)

        output, _ = self.decoder(
            decoder_features,
            hidden
        )

        logits = self.output_layer(output)

        return logits
    
    @torch.no_grad()
    def generate(
        self,
        z,
        eos_id,
        max_length,
        temperature=1.0,
        greedy=False
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        batch_size = z.size(0)
        device = z.device

        # Start each sequence with BOS
        current = torch.full(
            (batch_size, 1),
            self.bos_id,
            dtype=torch.long,
            device=device
        )

        generated = [current]

        # Initialize hidden state from latent vectors
        hidden = torch.tanh(
            self.latent_to_hidden(z)
        ).unsqueeze(0)

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device
        )

        for _ in range(max_length - 1):

            embedded = self.embedding(current)

            features = torch.cat(
                [embedded, z.unsqueeze(1)],
                dim=-1
            )

            output, hidden = self.decoder(
                features,
                hidden
            )

            logits = self.output_layer(
                output[:, -1]
            )

            # Prevent generation of BOS and PAD
            logits[:, self.bos_id] = float("-inf")
            logits[:, self.pad_id] = float("-inf")

            if greedy:

                next_token = logits.argmax(dim=-1)

            else:

                probabilities = torch.softmax(
                    logits / temperature,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                ).squeeze(-1)

            # Pad sequences that have already ended
            next_token = torch.where(
                finished,
                self.pad_id,
                next_token
            )

            finished = finished | (next_token == eos_id)

            current = next_token.unsqueeze(1)

            generated.append(current)

            if finished.all():
                break

        return torch.cat(generated, dim=1)

    def forward(self, x):

        mu, logvar = self.encode(x)

        z = self.reparameterize(mu, logvar)

        decoder_input = x[:, :-1]

        logits = self.decode(decoder_input, z)

        return logits, mu, logvar, z
    

def vae_loss(
    logits,
    targets,
    mu,
    logvar,
    pad_id=0,
    beta=1.0
):

    batch_size = targets.size(0)

    reconstruction_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        reduction="sum"
    ) / batch_size

    kl_loss = -0.5 * torch.sum(
        1 + logvar
        - mu.pow(2)
        - logvar.exp(),
        dim=1
    ).mean()

    total_loss = (
        reconstruction_loss
        + beta * kl_loss
    )

    return total_loss, reconstruction_loss, kl_loss