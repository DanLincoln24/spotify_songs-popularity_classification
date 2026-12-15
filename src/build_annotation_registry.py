import argparse
from pathlib import Path

import pandas as pd

from src.build_labeled_dataset import LABELS, build_dataset
from src.compare_annotations import load_annotations


def main():
    parser = argparse.ArgumentParser(description='Итоговый реестр разметки и источников')
    parser.add_argument('--output', type=Path, default=Path('data/annotations/final_registry.csv'))
    args = parser.parse_args()
    root = Path('data')
    first = load_annotations(root / 'annotations/annotator_1.json')
    second = load_annotations(root / 'annotations/annotator_2.json')
    merged = first.merge(second, on='image_id', suffixes=('_1', '_2'), validate='one_to_one')
    if set(first.image_id) != set(second.image_id) or not merged.track_name_1.eq(merged.track_name_2).all() or not merged.artists_1.eq(merged.artists_2).all():
        raise ValueError('Выгрузки разметчиков содержат разные треки')
    comparison = pd.read_csv(root / 'annotations/reconciliation/comparison.csv', keep_default_na=False)
    for column in ('image_id',):
        if comparison[column].duplicated().any():
            raise ValueError('Повторы в таблице сравнения')
    checked = merged.merge(comparison, on='image_id', suffixes=('_export', '_comparison'), validate='one_to_one')
    if len(checked) != len(merged) or len(checked) != len(comparison):
        raise ValueError('ID в сравнении и выгрузках отличаются')
    for column in ('track_name_1', 'artists_1', 'label_1', 'label_2'):
        export = column if column in ('track_name_1', 'artists_1') else column + '_export'
        compared = {'track_name_1': 'track_name', 'artists_1': 'artists'}.get(column, column + '_comparison')
        if not checked[export].eq(checked[compared]).all():
            raise ValueError(f'Выгрузки не соответствуют сравнению: {column}')
    dataset = build_dataset(root / 'interim/datasets/base_with_unlabeled.csv', root / 'annotations/reconciliation/comparison.csv', root / 'annotations/reconciliation/conflicts.csv')
    manual = dataset.loc[dataset.source == 'reccobeats', ['image_id', 'is_popular']]
    parts = []
    for name in ('pilot', 'main'):
        batch = pd.read_csv(root / f'interim/label_studio/label_studio_{name}.csv', keep_default_na=False)
        if len(batch) != (50 if name == 'pilot' else 100):
            raise ValueError(f'Некорректный размер партии {name}')
        parts.append(batch[['image_id', 'track_name', 'artists']].assign(batch_type=f'{name}_{50 if name == "pilot" else 100}'))
    batches = pd.concat(parts, ignore_index=True)
    manifest = pd.read_csv('reports/reccobeats_manifest.csv', keep_default_na=False)
    evidence = pd.read_csv(root / 'interim/evidence/track_evidence.csv', encoding='utf-8-sig', keep_default_na=False)
    if manifest.reccobeats_id.eq('').any() or manifest.access_date.eq('').any():
        raise ValueError('В манифесте отсутствуют идентификаторы источника или даты')
    result = merged.rename(columns={'track_name_1': 'track_name', 'artists_1': 'artists'}).drop(columns=['track_name_2', 'artists_2'])
    for frame in (batches, evidence):
        if frame.image_id.duplicated().any() or set(frame.image_id) != set(result.image_id):
            raise ValueError('ID партий или свидетельств различаются')
        identity = result[['image_id', 'track_name', 'artists']].merge(frame[['image_id', 'track_name', 'artists']], on='image_id', suffixes=('_annotation', '_source'), validate='one_to_one')
        if any(not identity[f'{col}_annotation'].eq(identity[f'{col}_source']).all() for col in ('track_name', 'artists')):
            raise ValueError('Название или исполнитель в партиях или свидетельствах не совпадают с разметкой')
    for frame, columns in [(manual, ['image_id', 'is_popular']), (batches, ['image_id', 'batch_type']),
                           (manifest, ['image_id', 'reccobeats_id', 'access_date']),
                           (evidence, ['image_id', 'предварительная_гипотеза', 'сведения', 'источник_сведений'])]:
        if frame.image_id.duplicated().any() or set(frame.image_id) != set(result.image_id):
            raise ValueError('ID реестра, разметки, партий или источников различаются')
        result = result.merge(frame[columns], on='image_id', validate='one_to_one')
    if len(result) != 150 or result.is_popular.isna().any():
        raise ValueError('Реестр должен содержать 150 размеченных треков')
    result['final_label'] = result.is_popular.map({v: k for k, v in LABELS.items()})
    result['status'] = result.label_1.eq(result.label_2).map({True: 'agreed', False: 'resolved'})
    result['source_platform'] = 'ReccoBeats'
    result['source_url'] = 'https://api.reccobeats.com/v1/track/' + result.reccobeats_id
    result['license'] = 'не подтверждена'
    result['annotator_name'] = ''
    result['reviewer_name'] = ''
    result['decision_reason'] = ''
    result = result[['image_id', 'track_name', 'artists', 'batch_type', 'label_1', 'label_2', 'final_label', 'is_popular', 'status', 'source_platform', 'source_url', 'access_date', 'license', 'annotator_name', 'reviewer_name', 'decision_reason', 'предварительная_гипотеза', 'сведения', 'источник_сведений']]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding='utf-8-sig')
    print(f'Записано {len(result)} треков: {args.output}')
    print(result.status.value_counts().to_string())


if __name__ == '__main__':
    main()
