import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.logistic import CHECKPOINTS, EPOCHS
from src.data.build_labeled_dataset import build_dataset
from src.eda.audit import load_and_audit
from src.synthetic.generate import COLUMNS, TARGET


def main():
    root = Path('data')
    output = root / 'processed/logistic_manual'
    output.mkdir(parents=True, exist_ok=True)
    clean, _ = load_and_audit(None, TARGET, ['track_name', 'artists'])
    train = pd.read_csv(root / 'processed/synthetic/train_real.csv')
    test = pd.read_csv(root / 'processed/synthetic/test_real.csv')
    for frame in (train, test):
        if frame.clean_row.duplicated().any() or not clean.iloc[frame.clean_row][COLUMNS + [TARGET]].reset_index(drop=True).equals(frame[COLUMNS + [TARGET]].reset_index(drop=True)):
            raise ValueError('Разбиение не соответствует исходным данным')
    if set(train.clean_row) & set(test.clean_row) or set(train.clean_row) | set(test.clean_row) != set(range(len(clean))):
        raise ValueError('Некорректное разбиение')
    merged = build_dataset(root / 'interim/datasets/base_with_unlabeled.csv', root / 'annotations/reconciliation/comparison.csv', root / 'annotations/reconciliation/conflicts.csv')
    manual = merged.loc[merged.source == 'reccobeats'].copy()
    raw_base = merged.loc[merged.source == 'base'].copy()
    for frame in (manual, raw_base):
        for col in ('track_name', 'artists'):
            frame[col + '_key'] = frame[col].astype('string').str.normalize('NFKC').str.strip().str.casefold()
    if len(manual.merge(raw_base, on=['track_name_key', 'artists_key'])) or len(manual.merge(raw_base, on=COLUMNS)):
        raise ValueError('Обнаружено пересечение ручной добавки и базы')
    if manual[COLUMNS + [TARGET]].isna().any().any() or not manual[TARGET].isin([0, 1]).all():
        raise ValueError('Некорректные данные ручной разметки')
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores, curves, predictions, assignments = [], [], [], []
    for fold, (tr, val) in enumerate(splits.split(train[COLUMNS], train[TARGET]), 1):
        assignments.extend({'fold': fold, 'clean_row': int(i), 'role': role} for role, indices in [('train', tr), ('validation', val)] for i in train.iloc[indices].clean_row)
        for variant in ('base', 'manual'):
            fit = train.iloc[tr][COLUMNS + [TARGET]]
            if variant == 'manual':
                fit = pd.concat([fit, manual[COLUMNS + [TARGET]]], ignore_index=True)
            validation = train.iloc[val]
            scaler = StandardScaler().fit(fit[COLUMNS])
            xtr, xval = scaler.transform(fit[COLUMNS]), scaler.transform(validation[COLUMNS])
            ytr, yval = fit[TARGET].to_numpy(), validation[TARGET].to_numpy()
            model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.001, random_state=42)
            start = time.perf_counter()
            for epoch in range(1, EPOCHS + 1):
                model.partial_fit(xtr, ytr, classes=np.array([0, 1]))
                if epoch in CHECKPOINTS:
                    curves.append({'variant': variant, 'fold': fold, 'epoch': epoch, 'train_loss': log_loss(ytr, model.predict_proba(xtr)), 'validation_loss': log_loss(yval, model.predict_proba(xval))})
            prob, pred = model.predict_proba(xval)[:, 1], model.predict(xval)
            scores.append({'variant': variant, 'fold': fold, 'f1': f1_score(yval, pred), 'accuracy': accuracy_score(yval, pred), 'precision': precision_score(yval, pred), 'recall': recall_score(yval, pred), 'log_loss': log_loss(yval, prob), 'seconds': time.perf_counter() - start})
            predictions.extend({'variant': variant, 'fold': fold, 'clean_row': int(i), 'actual': int(y), 'predicted': int(p), 'probability': float(q)} for i, y, p, q in zip(validation.clean_row, yval, pred, prob))
    scores = pd.DataFrame(scores)
    scores.to_csv(output / 'fold_metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'curves.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(assignments).to_csv(output / 'folds.csv', index=False)
    (output / 'config.json').write_text(json.dumps({'seed': 42, 'epochs': EPOCHS, 'eta0': 0.001, 'learning_rate': 'constant', 'loss': 'log_loss', 'features': COLUMNS, 'folds': 5}, indent=2), encoding='utf-8')
    summary = scores.groupby('variant')[['f1', 'accuracy', 'precision', 'recall', 'log_loss']].mean()
    paired = scores.pivot(index='fold', columns='variant', values='f1')
    delta = paired.manual - paired.base
    half = t.ppf(.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
    lines = ['# Логистическая регрессия', '', f'Проведено: подбор шага на базовых фолдах; 5 парных обучений базы и базы с ручной добавкой. Шаг 0,001, {EPOCHS} эпох, seed 42.', '', '| Данные | F1 | Accuracy | Precision | Recall | Log loss |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for variant, name in [('base', 'База'), ('manual', '+ ручная разметка')]:
        row = summary.loc[variant]
        lines.append(f'| {name} | {row.f1:.3f} | {row.accuracy:.3f} | {row.precision:.3f} | {row.recall:.3f} | {row.log_loss:.3f} |')
    conclusion = 'интервал включает ноль, убедительного изменения не видно' if delta.mean() - half <= 0 <= delta.mean() + half else 'направление изменения требует проверки на отложенном тесте'
    lines += ['', f'Разница F1 (ручная − база): {delta.mean():+.3f}; ориентировочный 95% t-интервал по пяти зависимым фолдам [{delta.mean()-half:+.3f}, {delta.mean()+half:+.3f}]; {conclusion}.', '', 'Оценка предварительная: настройки выбраны на этих же фолдах; метки ручных и базовых данных определены по разным критериям. Отложенный test не использован.', '']
    Path('reports/logistic/cross_validation.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string())
    print(f'F1 paired delta {delta.mean():+.4f}; 95% t interval [{delta.mean()-half:+.4f}, {delta.mean()+half:+.4f}]')


if __name__ == '__main__':
    main()
