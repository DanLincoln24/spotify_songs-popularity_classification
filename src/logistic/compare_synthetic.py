import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from src.logistic import CHECKPOINTS, EPOCHS
from src.data.build_labeled_dataset import build_dataset
from src.eda.audit import load_and_audit
from src.synthetic.generate import COLUMNS, TARGET


def get_folds():
    clean, _ = load_and_audit(None, TARGET, ['track_name', 'artists'])
    train = pd.read_csv('data/processed/synthetic/train_real.csv')
    test = pd.read_csv('data/processed/synthetic/test_real.csv')
    for frame in (train, test):
        if frame.clean_row.duplicated().any() or not clean.iloc[frame.clean_row][COLUMNS + [TARGET]].reset_index(drop=True).equals(frame[COLUMNS + [TARGET]].reset_index(drop=True)):
            raise ValueError('Разбиение не соответствует исходным данным')
    if set(train.clean_row) & set(test.clean_row) or set(train.clean_row) | set(test.clean_row) != set(range(len(clean))):
        raise ValueError('Некорректное разбиение')
    return train, list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train[COLUMNS], train[TARGET]))


def main():
    root = Path('data')
    output = root / 'processed/logistic_synthetic'
    train, splits = get_folds()
    baseline = pd.read_csv(root / 'processed/logistic_manual/fold_metrics.csv')
    config = json.loads((root / 'processed/logistic_manual/config.json').read_text(encoding='utf-8'))
    if config != {'seed': 42, 'epochs': EPOCHS, 'eta0': 0.001, 'learning_rate': 'constant', 'loss': 'log_loss', 'features': COLUMNS, 'folds': 5}:
        raise ValueError('Настройки предыдущего сравнения изменились')
    assignments = pd.read_csv(root / 'processed/logistic_manual/folds.csv')
    synthetic = pd.read_csv(root / 'processed/synthetic/synthetic.csv')
    if len(synthetic) != 2000 or synthetic[COLUMNS + [TARGET]].isna().any().any() or not synthetic[TARGET].isin([0, 1]).all() or synthetic.method.value_counts().to_dict() != {'tvae': 1500, 'noise': 500}:
        raise ValueError('Некорректная синтетическая выборка')
    merged = build_dataset(root / 'interim/datasets/base_with_unlabeled.csv', root / 'annotations/reconciliation/comparison.csv', root / 'annotations/reconciliation/conflicts.csv')
    manual = merged.loc[merged.source == 'reccobeats'].copy()
    raw_base = merged.loc[merged.source == 'base'].copy()
    for frame in (manual, raw_base):
        for col in ('track_name', 'artists'):
            frame[col + '_key'] = frame[col].astype('string').str.normalize('NFKC').str.strip().str.casefold()
    if len(manual.merge(raw_base, on=['track_name_key', 'artists_key'])) or len(manual.merge(raw_base, on=COLUMNS)):
        raise ValueError('Обнаружено пересечение ручной добавки и базы')
    rows, predictions, curves = [], [], []
    for fold, (tr, val) in enumerate(splits, 1):
        for role, indices in [('train', tr), ('validation', val)]:
            saved = assignments[(assignments.fold == fold) & (assignments.role == role)]
            if set(saved.clean_row) != set(train.iloc[indices].clean_row) or len(saved) != len(indices):
                raise ValueError('Фолды не совпадают с предыдущим сравнением')
        for variant in ('synthetic', 'combined'):
            parts = [train.iloc[tr][COLUMNS + [TARGET]], synthetic[COLUMNS + [TARGET]]]
            if variant == 'combined':
                parts.append(manual[COLUMNS + [TARGET]])
            fit = pd.concat(parts, ignore_index=True)
            scaler = StandardScaler().fit(fit[COLUMNS])
            xtr, xval = scaler.transform(fit[COLUMNS]), scaler.transform(train.iloc[val][COLUMNS])
            ytr, yval = fit[TARGET].to_numpy(), train.iloc[val][TARGET].to_numpy()
            model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.001, random_state=42)
            for epoch in range(1, EPOCHS + 1):
                model.partial_fit(xtr, ytr, classes=np.array([0, 1]))
                if epoch in CHECKPOINTS:
                    curves.append({'variant': variant, 'fold': fold, 'epoch': epoch, 'train_loss': log_loss(ytr, model.predict_proba(xtr)), 'validation_loss': log_loss(yval, model.predict_proba(xval))})
            pred, prob = model.predict(xval), model.predict_proba(xval)[:, 1]
            rows.append({'variant': variant, 'fold': fold, 'f1': f1_score(yval, pred), 'accuracy': accuracy_score(yval, pred), 'precision': precision_score(yval, pred, zero_division=0), 'recall': recall_score(yval, pred, zero_division=0), 'log_loss': log_loss(yval, prob)})
            predictions.extend({'variant': variant, 'fold': fold, 'clean_row': int(i), 'actual': int(y), 'predicted': int(p), 'probability': float(q)} for i, y, p, q in zip(train.iloc[val].clean_row, yval, pred, prob))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / 'fold_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'curves.csv', index=False)
    scores = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
    summary = scores.groupby('variant')[['f1', 'accuracy', 'precision', 'recall', 'log_loss']].mean()
    names = {'base': 'База', 'manual': '+ ручная', 'synthetic': '+ синтетика', 'combined': '+ обе добавки'}
    lines = ['# Логистическая регрессия', '', f'Проведено: 4 варианта × 5 общих фолдов; {EPOCHS} эпох, шаг 0,001, seed 42.', '', '| Данные | F1 | Accuracy | Precision | Recall | Log loss |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for variant, name in names.items():
        row = summary.loc[variant]
        lines.append(f'| {name} | {row.f1:.3f} | {row.accuracy:.3f} | {row.precision:.3f} | {row.recall:.3f} | {row.log_loss:.3f} |')
    lines += ['', 'Ограничение: генератор обучен на всём train, включая проверочные фолды; синтетические варианты подвержены утечке и их оценки могут быть оптимистичны. Настройки также подбирались на этих фолдах. Отложенный test в кросс-валидации не использован.', '', 'Результаты отложенного теста: `reports/logistic/test.md` после запуска `src.logistic.evaluate_test`.', '']
    Path('reports/logistic/cross_validation.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string())


if __name__ == '__main__':
    main()
