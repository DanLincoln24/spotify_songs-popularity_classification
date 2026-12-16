import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from src.data.collect_reccobeats import API, AUDIO, FEATURES, get, write_annotation_batches
from src.data.prepare_base import DEFAULT_OUTPUT

MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "reccobeats.csv"


def signature(row):
    values = [str(row[col]) if col in FEATURES[:2] else format(float(row[col]), ".8g") for col in FEATURES]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def restore(output_dir: Path):
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    if manifest.reccobeats_id.duplicated().any() or manifest.image_id.duplicated().any():
        raise ValueError("Повтор идентификатора в реестре")
    session = requests.Session()
    tracks, audio = {}, {}
    ids = manifest.reccobeats_id.tolist()
    for start in range(0, len(ids), 40):
        params = {"ids": ",".join(ids[start:start + 40])}
        tracks.update({item["id"]: item for item in get(session, "/track", params).get("content", [])})
        audio.update({item["id"]: item for item in get(session, "/audio-features", params).get("content", [])})
    rows = []
    for record in manifest.to_dict("records"):
        item_id = record["reccobeats_id"]
        if item_id not in tracks or item_id not in audio:
            raise ValueError(f"Нет данных ReccoBeats для {item_id}")
        track, feature = tracks[item_id], audio[item_id]
        row = {"image_id": record["image_id"], "track_name": track["trackTitle"], "artists": ";".join(artist["name"] for artist in track["artists"])}
        row.update({col: feature[col] for col in AUDIO})
        row["duration_ms"] = track["durationMs"]
        if signature(row) != record["feature_sha256"]:
            raise ValueError(f"Данные трека {item_id} изменились; восстановление остановлено")
        row.update({"reccobeats_id": item_id, "spotify_url": track.get("href"), "isrc": track.get("isrc"), "popularity": record["popularity"], "selection_class": 0 if record["popularity"] <= 25 else 1, "source_url": API + "/track/" + item_id, "access_date": record["access_date"], "search_term": record["search_term"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    base = pd.read_csv(DEFAULT_OUTPUT)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = output_dir / "reccobeats"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(candidates_dir / "reccobeats_candidates.csv", index=False)
    write_annotation_batches(df, output_dir / "label_studio")
    base["source"] = "base"
    additions = df[FEATURES].copy()
    additions["is_popular"] = pd.NA
    additions["source"] = "reccobeats"
    additions["image_id"] = df["image_id"]
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([base, additions], ignore_index=True).to_csv(dataset_dir / "base_with_unlabeled.csv", index=False)
    print(f"Восстановлено {len(df)} треков в {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/interim"))
    restore(parser.parse_args().output)
