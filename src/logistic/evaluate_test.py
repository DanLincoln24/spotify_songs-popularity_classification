import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.logistic import EPOCHS
from src.data.build_labeled_dataset import build_dataset
from src.synthetic.generate import COLUMNS, TARGET
from src.logistic.compare_synthetic import get_folds


def main():
    root = Path('data')
    train, _ = get_folds()
    test = pd.read_csv(root / 'processed/synthetic/test_real.csv')
    synthetic = pd.read_csv(root / 'processed/synthetic/synthetic.csv')
    summary = json.loads((root / 'processed/synthetic/summary.json').read_text(encoding='utf-8'))
    if summary['seed'] != 42 or summary['train_rows'] != len(train) or summary['test_rows'] != len(test) or summary['synthetic_rows'] != len(synthetic) or summary['method_counts'] != {'tvae': 1500, 'noise': 500}:
        raise ValueError('Метаданные синтетики не соответствуют разбиению')
    if synthetic.method.value_counts().to_dict() != {'tvae': 1500, 'noise': 500} or synthetic[COLUMNS + [TARGET]].isna().any().any() or not synthetic[TARGET].isin([0, 1]).all():
        raise ValueError('Некорректная синтетика')
    merged = build_dataset(root / 'interim/datasets/base_with_unlabeled.csv', root / 'annotations/reconciliation/comparison.csv', root / 'annotations/reconciliation/conflicts.csv')
    manual = merged.loc[merged.source == 'reccobeats'].copy()
    base = merged.loc[merged.source == 'base'].copy()
    for frame in (manual, base):
        for col in ('track_name', 'artists'):
            frame[col + '_key'] = frame[col].astype('string').str.normalize('NFKC').str.strip().str.casefold()
    if len(manual.merge(base, on=['track_name_key', 'artists_key'])) or len(manual.merge(base, on=COLUMNS)):
        raise ValueError('Пересечение ручной добавки и базы')
    out = root / 'processed/logistic_test'
    out.mkdir(parents=True, exist_ok=True)
    metrics, predictions, matrices = [], [], []
    for variant in ('base', 'manual', 'synthetic', 'combined'):
        parts = [train[COLUMNS + [TARGET]]]
        if variant in ('manual', 'combined'):
            parts.append(manual[COLUMNS + [TARGET]])
        if variant in ('synthetic', 'combined'):
            parts.append(synthetic[COLUMNS + [TARGET]])
        fit = pd.concat(parts, ignore_index=True)
        if fit.isna().any().any() or not fit[TARGET].isin([0, 1]).all():
            raise ValueError('Некорректные данные обучения')
        start = time.perf_counter()
        scaler = StandardScaler().fit(fit[COLUMNS])
        xtr, xtest = scaler.transform(fit[COLUMNS]), scaler.transform(test[COLUMNS])
        model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.001, random_state=42)
        for _ in range(EPOCHS):
            model.partial_fit(xtr, fit[TARGET].to_numpy(), classes=np.array([0, 1]))
        seconds = time.perf_counter() - start
        pred, prob = model.predict(xtest), model.predict_proba(xtest)[:, 1]
        y = test[TARGET].to_numpy()
        metrics.append({'variant': variant, 'train_rows': len(fit), 'f1': f1_score(y, pred), 'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0), 'log_loss': log_loss(y, prob), 'seconds': seconds})
        predictions.extend({'variant': variant, 'clean_row': int(i), 'actual': int(a), 'predicted': int(p), 'probability': float(q)} for i, a, p, q in zip(test.clean_row, y, pred, prob))
        matrix = confusion_matrix(y, pred, labels=[0, 1])
        matrices.extend({'variant': variant, 'actual': i, 'predicted': j, 'count': int(matrix[i, j])} for i in (0, 1) for j in (0, 1))
    results = pd.DataFrame(metrics)
    results.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(matrices).to_csv(out / 'confusion_matrices.csv', index=False)
    (out / 'config.json').write_text(json.dumps({'seed': 42, 'epochs': EPOCHS, 'eta0': 0.001, 'learning_rate': 'constant', 'loss': 'log_loss', 'features': COLUMNS}, indent=2), encoding='utf-8')
    names = {'base': 'База', 'manual': '+ ручная', 'synthetic': '+ синтетика', 'combined': '+ обе добавки'}
    lines = ['# Проверка на отложенном тесте', '', f'Train: {len(train)} базовых треков; test: {len(test)} реальных треков. Четыре модели: {EPOCHS} эпох, шаг 0,001, seed 42.', '', '| Данные | F1 | Accuracy | Precision | Recall | Log loss |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in results.itertuples():
        lines.append(f'| {names[row.variant]} | {row.f1:.3f} | {row.accuracy:.3f} | {row.precision:.3f} | {row.recall:.3f} | {row.log_loss:.3f} |')
    lines += ['', 'Test не использовался при обучении моделей и генератора. Настройки выбирались на train; ручные и исходные метки получены по разным критериям.', '', 'Для кросс-валидации с синтетикой сохраняется ограничение: генератор видел проверочные фолды.', '']
    Path('reports/logistic/test.md').write_text('\n'.join(lines), encoding='utf-8')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
