import argparse
from pathlib import Path

import pandas as pd


LABELS = {"not_popular": 0, "popular": 1}


def build_dataset(data_path, comparison_path, conflicts_path):
    data = pd.read_csv(data_path, keep_default_na=False)
    comparison = pd.read_csv(comparison_path, keep_default_na=False)
    conflicts = pd.read_csv(conflicts_path, keep_default_na=False)

    def check_ids(frame, name):
        if "image_id" not in frame or frame.image_id.eq("").any() or frame.image_id.duplicated().any():
            raise ValueError(f"{name}: пустые или повторяющиеся image_id")

    check_ids(comparison, "comparison")
    check_ids(conflicts, "conflicts")
    if not {"source", "is_popular", "image_id"}.issubset(data.columns):
        raise ValueError("В исходном датасете отсутствуют обязательные столбцы")
    if not data.source.isin(["base", "reccobeats"]).all():
        raise ValueError("Неизвестный источник строк")
    base = data.loc[data.source == "base"].copy()
    new = data.loc[data.source == "reccobeats"].copy()
    check_ids(new, "reccobeats")
    if not base.is_popular.isin(["0", "1"]).all() or not new.is_popular.eq("").all():
        raise ValueError("Некорректные исходные метки базовых или новых строк")
    if set(new.image_id) != set(comparison.image_id):
        raise ValueError("Наборы ID новых треков и разметки различаются")

    required = {"image_id", "track_name", "artists", "label_1", "label_2", "final_label"}
    if not required.issubset(comparison.columns) or not required.issubset(conflicts.columns):
        raise ValueError("В таблицах разметки отсутствуют обязательные столбцы")
    if not comparison.label_1.isin(LABELS).all() or not comparison.label_2.isin(LABELS).all():
        raise ValueError("Некорректные первичные метки")
    disputed = comparison.loc[comparison.label_1 != comparison.label_2].copy()
    if set(disputed.image_id) != set(conflicts.image_id):
        raise ValueError("Список конфликтов не соответствует первичным меткам")
    checked = disputed.merge(conflicts, on="image_id", suffixes=("_comparison", "_conflict"), validate="one_to_one")
    for column in ["track_name", "artists", "label_1", "label_2"]:
        if not checked[f"{column}_comparison"].eq(checked[f"{column}_conflict"]).all():
            raise ValueError(f"Конфликты не соответствуют сравнению: {column}")
    if not conflicts.final_label.isin(LABELS).all():
        raise ValueError("Не для всех конфликтов указана допустимая итоговая метка")
    agreed = comparison.loc[comparison.label_1 == comparison.label_2].copy()
    if not agreed.final_label.eq(agreed.label_1).all():
        raise ValueError("Итоговые метки совпавших оценок некорректны")

    labels = pd.concat([agreed[["image_id", "final_label"]], conflicts[["image_id", "final_label"]]])
    new = new.merge(comparison[["image_id", "track_name", "artists"]], on="image_id", suffixes=("", "_annotation"), validate="one_to_one")
    for column in ["track_name", "artists"]:
        if not new[column].eq(new[f"{column}_annotation"]).all():
            raise ValueError(f"Данные треков не совпадают: {column}")
        new = new.drop(columns=f"{column}_annotation")
    new = new.merge(labels, on="image_id", validate="one_to_one")
    new["is_popular"] = new.pop("final_label").map(LABELS).astype(int)
    base["is_popular"] = base.is_popular.astype(int)
    return pd.concat([base, new], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Формирование обогащённого датасета с согласованной разметкой")
    parser.add_argument("--data", type=Path, default=Path("data/interim/datasets/base_with_unlabeled.csv"))
    parser.add_argument("--comparison", type=Path, default=Path("data/annotations/reconciliation/comparison.csv"))
    parser.add_argument("--conflicts", type=Path, default=Path("data/annotations/reconciliation/conflicts.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/enriched_labeled.csv"))
    args = parser.parse_args()
    result = build_dataset(args.data, args.comparison, args.conflicts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as output:
        result.to_csv(output, index=False)
    print(f"Сохранено {len(result)} строк в {args.output}")
    print(result.groupby(["source", "is_popular"]).size().to_string())


if __name__ == "__main__":
    main()
