import argparse
from pathlib import Path

import pandas as pd

from src.data.collect_reccobeats import write_annotation_batches


def main():
    parser = argparse.ArgumentParser(description="Подготовка партий для Label Studio")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/interim/label_studio"))
    args = parser.parse_args()

    data_path = args.data or Path("data/interim/reccobeats/reccobeats_candidates.csv")
    if args.data is None and not data_path.exists():
        data_path = Path("data/interim/reccobeats_candidates.csv")
    candidates = pd.read_csv(data_path)
    write_annotation_batches(candidates, args.output)
    print(f"Партии для разметки сохранены в {args.output}")


if __name__ == "__main__":
    main()
