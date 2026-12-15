import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile

import pandas as pd
import requests

DATASET_URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/c4609440b24ac4075899f6e60b33775acbe00827/dataset.csv"
DATASET_SHA256 = "b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "base_spotify_2000.csv"
FEATURES = ["track_name", "artists", "danceability", "energy", "loudness", "speechiness", "acousticness", "valence", "tempo", "duration_ms"]
SEED = 42


def prepare_dataset(output_path: str | Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    response = requests.get(DATASET_URL, timeout=120)
    response.raise_for_status()

    if hashlib.sha256(response.content).hexdigest() != DATASET_SHA256:
        raise ValueError("Контрольная сумма датасета Hugging Face не совпадает")

    source = pd.read_csv(BytesIO(response.content))
    low = source.loc[source["popularity"] <= 25].sample(n=1000, random_state=SEED).copy()
    high = source.loc[source["popularity"] >= 60].sample(n=1000, random_state=SEED).copy()

    low["is_popular"] = 0
    high["is_popular"] = 1

    result = pd.concat([low, high], ignore_index=True).sample(frac=1, random_state=SEED)
    result = result[FEATURES + ["is_popular"]].reset_index(drop=True)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False, suffix=".tmp") as file:
            temporary_path = Path(file.name)
            result.to_csv(file, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Формирование датасета Spotify")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    args = parser.parse_args()
    result = prepare_dataset(args.output)
    print(f"Сохранено {len(result)} строк в {args.output}")
