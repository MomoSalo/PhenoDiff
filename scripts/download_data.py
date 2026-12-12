from pathlib import Path

import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

URL = (
    "https://media.githubusercontent.com/media/"
    "molecularsets/moses/master/data/dataset_v1.csv"
)

OUTPUT_PATH = DATA_DIR / "moses.csv"


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        print(f"Dataset already exists: {OUTPUT_PATH}")
        return

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    print("Downloading MOSES dataset...")

    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()

        total_size = int(
            response.headers.get("content-length", 0)
        )

        with open(temp_path, "wb") as file, tqdm(
            total=total_size or None,
            unit="B",
            unit_scale=True,
            desc="MOSES"
        ) as progress:

            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

    temp_path.replace(OUTPUT_PATH)

    print(f"Dataset saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    download_dataset()