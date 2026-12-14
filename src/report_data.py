import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.build_labeled_dataset import build_dataset
from src.compare_annotations import load_annotations
from src.eda.audit import load_and_audit
from src.generate_synthetic import COLUMNS, TARGET, evaluate


def agreement(first, second, ids):
    joined = first.merge(second, on="image_id", suffixes=("_1", "_2"), validate="one_to_one")
    joined = joined[joined.image_id.isin(ids)]
    if len(joined) != len(ids):
        raise ValueError("Не все ID найдены в обеих выгрузках")
    matches = int(joined.label_1.eq(joined.label_2).sum())
    return len(joined), matches, cohen_kappa_score(joined.label_1, joined.label_2)


def make_report():
    root = Path("data")
    base, audit = load_and_audit(root / "raw/base_spotify_2000.csv", TARGET, ["track_name", "artists"])
    merged = build_dataset(root / "interim/datasets/base_with_unlabeled.csv", root / "annotations/reconciliation/comparison.csv", root / "annotations/reconciliation/conflicts.csv")
    manual = merged[merged.source == "reccobeats"].copy()
    synthetic = pd.read_csv(root / "processed/synthetic/synthetic.csv")
    train = pd.read_csv(root / "processed/synthetic/train_real.csv")
    first_path, second_path = root / "annotations/annotator_1.json", root / "annotations/annotator_2.json"
    first, second = load_annotations(first_path), load_annotations(second_path)
    if set(first.image_id) != set(second.image_id) or set(first.image_id) != set(manual.image_id):
        raise ValueError("ID разметки и новых данных различаются")
    pilot = pd.read_csv(root / "interim/label_studio/label_studio_pilot.csv")
    tests = evaluate(train, synthetic)
    comparisons = [("База", base), ("Ручная добавка", manual), ("Синтетика", synthetic),
                   ("База + ручная", pd.concat([base, manual], ignore_index=True)),
                   ("База + синтетика", pd.concat([base, synthetic], ignore_index=True)),
                   ("База + обе добавки", pd.concat([base, manual, synthetic], ignore_index=True))]
    lines = ["# Данные и разметка", "", "Показатели пересчитаны из локальных файлов; варианты ниже описывают состав данных, а не обучающие фолды.", "",
             "| Выборка | Строк | Класс 0 | Класс 1 | Пропуски в признаках и метке |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, frame in comparisons:
        if not frame[TARGET].isin([0, 1]).all():
            raise ValueError(f"Некорректные метки: {name}")
        counts = frame[TARGET].value_counts()
        lines.append(f"| {name} | {len(frame)} | {counts.get(0, 0)} | {counts.get(1, 0)} | {frame[COLUMNS + [TARGET]].isna().sum().sum()} |")
    lines += ["", f"Исходная база: {audit['raw_rows']} строк; после очистки — {audit['clean_rows']}, исключено {audit['cleaning_rows_removed']} (в том числе {audit['conflicting_rows_removed']} с конфликтными метками).", "",
              "## Разметка", "", "| Партия | Треков | Совпадений | Согласие | Каппа Коэна |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, ids in [("Пилот", set(pilot.image_id)), ("Все", set(first.image_id))]:
        n, matches, kappa = agreement(first, second, ids)
        lines.append(f"| {name} | {n} | {matches} | {matches / n:.1%} | {kappa:.3f} |")
    conflict_count = int((first.set_index('image_id').label != second.set_index('image_id').label.reindex(first.image_id).to_numpy()).sum())
    lines += ["", f"Первичных расхождений: {conflict_count}; итоговые метки взяты из файла согласования. Метрики выше относятся к независимым оценкам до согласования."]
    for path in (first_path, second_path):
        tasks = json.loads(path.read_text(encoding="utf-8-sig"))
        available = sum(isinstance(t['annotations'][0].get('lead_time'), (int, float)) and not isinstance(t['annotations'][0].get('lead_time'), bool) for t in tasks)
        lines.append(f"- {path.name}: время разметки указано для {available} из {len(tasks)} карточек.")
    lines += ["", "## Медианы признаков", "", "| Признак | База | Ручные | Синтетика | База + ручные | База + синтетика | База + обе |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for column in COLUMNS:
        values = " | ".join(f"{frame[column].median():.3g}" for _, frame in comparisons)
        lines.append(f"| {column} | {values} |")
    overlap = len(manual.merge(base, on=COLUMNS))
    lines += ["", f"Точных совпадений векторов аудиопризнаков ручной добавки с очищенной базой: {overlap}."]
    methods = synthetic.method.value_counts()
    lines += ["", "## Синтетика", "", f"TVAE: {methods.get('tvae', 0)}; шумовая аугментация: {methods.get('noise', 0)} ({methods.get('noise', 0) / len(synthetic):.1%}).",
              f"Сравнение с реальным train по 8 признакам и 2 классам: KS p < 0,05 — {int((tests.ks_pvalue < 0.05).sum())}/16; Манн — Уитни p < 0,05 — {int((tests.mw_pvalue < 0.05).sum())}/16. Поправка на множественные сравнения не применялась.",
              "", "Подробные тесты и t-SNE: `data/processed/synthetic/statistical_tests.csv` и `data/processed/synthetic/tsne.png`; они создаются генератором синтетики. Статистические различия не оценивают полезность для классификатора.",
              "", "Ручные метки отражают экспертную узнаваемость, базовые — пороги Spotify popularity; критерии могут не совпадать. Текущая синтетика создана для одного разбиения: для кросс-валидации её нужно генерировать внутри каждого обучающего фолда.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Краткий отчёт по данным и разметке")
    parser.add_argument("--output", type=Path, default=Path("reports/data_summary.md"))
    args = parser.parse_args()
    report = make_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Отчёт сохранён: {args.output}")


if __name__ == "__main__":
    main()
