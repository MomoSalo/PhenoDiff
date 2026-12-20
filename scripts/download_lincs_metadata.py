from pathlib import Path

import requests
import pandas as pd

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/lincs"

BASE_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/"
    "GSE70nnn/GSE70138/suppl/"
)

FILES = {
    "sig": "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
    "pert": "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
    "gene": "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz"
}


def download(filename):

    path = DATA_DIR / filename

    if path.exists():
        print(f"Already downloaded: {filename}")
        return path

    url = BASE_URL + filename
    temp_path = path.with_suffix(".tmp")

    with requests.get(
        url, stream=True, timeout=60
    ) as response:

        response.raise_for_status()

        total = int(
            response.headers.get("content-length", 0)
        )

        with open(temp_path, "wb") as file, tqdm(
            total=total or None,
            desc=filename,
            unit="B",
            unit_scale=True
        ) as progress:

            for chunk in response.iter_content(8192):

                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

    temp_path.replace(path)

    return path


def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tables = {}

    for name, filename in FILES.items():

        path = download(filename)

        df = pd.read_csv(
            path,
            sep="\t",
            compression="gzip",
            low_memory=False,
            na_values=["-666", "-666.0"]
        )

        tables[name] = df

        print(f"\n{name.upper()} TABLE")
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))

    # Analyze compound perturbations
    sig = tables["sig"]

    compounds = sig[
        sig["pert_type"] == "trt_cp"
    ].copy()

    print("\nCompound signatures:", len(compounds))

    print(
        "Unique compound IDs:",
        compounds["pert_id"].nunique()
    )

    # Number of signatures and compounds per cell line
    cell_stats = compounds.groupby("cell_id").agg(
        signatures=("sig_id", "count"),
        unique_compounds=("pert_id", "nunique")
    )

    print("\nCell lines:")
    print(
        cell_stats.sort_values(
            "unique_compounds",
            ascending=False
        )
    )

    # Find well-represented experimental conditions
    context_columns = [
        "cell_id", "pert_idose", "pert_itime"
    ]

    if all(c in compounds.columns for c in context_columns):

        context_stats = compounds.groupby(
            context_columns
        ).agg(
            signatures=("sig_id", "count"),
            unique_compounds=("pert_id", "nunique")
        )

        print("\nTop experimental contexts:")
        print(
            context_stats.sort_values(
                "unique_compounds",
                ascending=False
            ).head(20)
        )

    # Count landmark genes
    genes = tables["gene"]

    if "pr_is_lm" in genes.columns:

        print(
            "\nLandmark genes:",
            (pd.to_numeric(
                genes["pr_is_lm"],
                errors="coerce"
            ) == 1).sum()
        )

    print("\nMetadata exploration completed!")


if __name__ == "__main__":
    main()