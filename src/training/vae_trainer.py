import torch

from tqdm import tqdm
from src.models.vae import vae_loss


def run_epoch(
    model,
    loader,
    device,
    beta,
    optimizer=None,
    gradient_clip=1.0
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_reconstruction = 0.0
    total_kl = 0.0

    total_correct = 0
    total_tokens = 0
    total_molecules = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for batch in progress:

            batch = batch.to(device)

            targets = batch[:, 1:]

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits, mu, logvar, _ = model(batch)

            loss, reconstruction, kl = vae_loss(
                logits,
                targets,
                mu,
                logvar,
                pad_id=model.pad_id,
                beta=beta
            )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip
                )

                optimizer.step()

            batch_size = batch.size(0)

            total_loss += loss.item() * batch_size

            total_reconstruction += (
                reconstruction.item() * batch_size
            )

            total_kl += kl.item() * batch_size

            total_molecules += batch_size

            # Token-level accuracy
            predictions = logits.argmax(dim=-1)

            mask = targets != model.pad_id

            total_correct += (
                (predictions == targets) & mask
            ).sum().item()

            total_tokens += mask.sum().item()

            progress.set_postfix(
                loss=f"{loss.item():.3f}",
                kl=f"{kl.item():.3f}"
            )

    return {
        "loss": total_loss / total_molecules,
        "reconstruction": (
            total_reconstruction / total_molecules
        ),
        "kl": total_kl / total_molecules,
        "accuracy": total_correct / total_tokens
    }