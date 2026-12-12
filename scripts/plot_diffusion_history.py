from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

df = pd.read_csv(
    RESULTS_DIR / "diffusion_history.csv"
)

plt.figure(figsize=(10, 5))

plt.plot(
    df["epoch"],
    df["train_loss"],
    label="Training MSE"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    label="Validation MSE"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("DDPM Training History")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "diffusion_training_curves.png",
    dpi=200
)

print(df.tail(10).to_string(index=False))

plt.show()