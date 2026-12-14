import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


LABELS = {"popular", "not_popular"}


def load_annotations(path):
    tasks = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path}: ожидается непустой список задач")

    rows = []
    for task in tasks:
        data = task.get("data", {})
        track_id = data.get("image_id")
        annotations = task.get("annotations", [])
        if not isinstance(track_id, str) or not track_id.strip():
            raise ValueError(f"{path}: отсутствует image_id")
        if len(annotations) != 1 or annotations[0].get("was_cancelled", False):
            raise ValueError(f"{path}: для {track_id} нужна одна завершённая аннотация")
        annotation = annotations[0]
        choices = [result for result in annotation.get("result", [])
                   if result.get("from_name") == "label" and result.get("type") == "choices"]
        if len(choices) != 1:
            raise ValueError(f"{path}: для {track_id} нужна одна метка label")
        values = choices[0].get("value", {}).get("choices", [])
        if len(values) != 1 or values[0] not in LABELS:
            raise ValueError(f"{path}: некорректная метка для {track_id}")
        rows.append({"image_id": track_id, "track_name": data.get("track_name"),
                     "artists": data.get("artists"), "label": values[0],
                     "lead_time": annotation.get("lead_time")})

    frame = pd.DataFrame(rows)
    if frame.image_id.duplicated().any():
        raise ValueError(f"{path}: повторяются image_id")
    if frame[["track_name", "artists"]].isna().any().any():
        raise ValueError(f"{path}: отсутствуют название или исполнитель")
    return frame


def compare(first_path, second_path, output_dir):
    first = load_annotations(first_path)
    second = load_annotations(second_path)
    first_ids, second_ids = set(first.image_id), set(second.image_id)
    if first_ids != second_ids:
        raise ValueError(f"Разные наборы ID: только в первом {sorted(first_ids - second_ids)}, только во втором {sorted(second_ids - first_ids)}")

    merged = first.merge(second, on="image_id", suffixes=("_1", "_2"), validate="one_to_one")
    different_tracks = (merged.track_name_1 != merged.track_name_2) | (merged.artists_1 != merged.artists_2)
    if different_tracks.any():
        raise ValueError(f"Не совпадают данные треков: {merged.loc[different_tracks, 'image_id'].tolist()}")

    merged = merged.rename(columns={"track_name_1": "track_name", "artists_1": "artists"})
    merged = merged.drop(columns=["track_name_2", "artists_2"])
    merged["status"] = merged.label_1.eq(merged.label_2).map({True: "agreed", False: "conflict"})
    merged["final_label"] = merged.label_1.where(merged.status == "agreed", "")
    conflicts = merged.loc[merged.status == "conflict"].copy()
    kappa = float(cohen_kappa_score(merged.label_1, merged.label_2))
    summary = {"total": len(merged), "agreement_count": int((merged.status == "agreed").sum()),
               "conflicts": len(conflicts), "agreement": float((merged.status == "agreed").mean()),
               "cohen_kappa": kappa if math.isfinite(kappa) else None,
               "lead_time_available": {"annotator_1": int(merged.lead_time_1.notna().sum()),
                                       "annotator_2": int(merged.lead_time_2.notna().sum())}}

    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [output_dir / "comparison.csv", output_dir / "conflicts.csv", output_dir / "summary.json"]
    if any(path.exists() for path in targets):
        raise FileExistsError(f"Результаты уже существуют в {output_dir}; выберите другой --output")
    merged.to_csv(targets[0], index=False, encoding="utf-8-sig")
    conflicts.to_csv(targets[1], index=False, encoding="utf-8-sig")
    targets[2].write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сверка двух выгрузок Label Studio")
    parser.add_argument("--first", type=Path, default=Path("data/annotations/annotator_1.json"))
    parser.add_argument("--second", type=Path, default=Path("data/annotations/annotator_2.json"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/reconciliation"))
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.output), ensure_ascii=False, indent=2))
