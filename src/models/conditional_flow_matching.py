import torch
import torch.nn as nn


class TranscriptomicEncoder(nn.Module):

    def __init__(self, input_dim=979, condition_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, condition_dim),
        )

    def forward(self, condition):
        return self.network(condition)


class ConditionalVelocityPredictor(nn.Module):

    def __init__(
        self,
        backbone,
        latent_dim=64,
        input_dim=979,
        condition_dim=64,
    ):
        super().__init__()

        self.backbone = backbone

        # Freeze the pretrained unconditional model
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.condition_encoder = TranscriptomicEncoder(
            input_dim=input_dim,
            condition_dim=condition_dim,
        )

        self.adapter = nn.Sequential(
            nn.Linear(
                2 * latent_dim + condition_dim + 1,
                128,
            ),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

        # Initially recover the unconditional model
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, z_t, t, condition):

        t = t.reshape(-1)

        self.backbone.eval()

        with torch.no_grad():
            v_base = self.backbone(z_t, t)

        c = self.condition_encoder(condition)

        h = torch.cat(
            [z_t, v_base, c, t.unsqueeze(-1)],
            dim=-1,
        )

        v_condition = self.adapter(h)

        return v_base + v_condition