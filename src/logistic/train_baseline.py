import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.logistic import EPOCHS
from src.eda.audit import load_and_audit
from src.synthetic.generate import COLUMNS, TARGET


def main():
    output = Path('data/processed/baseline')
    output.mkdir(parents=True, exist_ok=True)
    clean, _ = load_and_audit(None, TARGET, ['track_name', 'artists'])
    train = pd.read_csv('data/processed/synthetic/train_real.csv')
    test = pd.read_csv('data/processed/synthetic/test_real.csv')
    ids, test_ids = train.clean_row, test.clean_row
    if ids.duplicated().any() or test_ids.duplicated().any() or set(ids) & set(test_ids) or set(ids) | set(test_ids) != set(range(len(clean))):
        raise ValueError('Некорректное разбиение train/test')
    for frame in (train, test):
        expected = clean.iloc[frame.clean_row][COLUMNS + [TARGET]].reset_index(drop=True)
        if not expected.equals(frame[COLUMNS + [TARGET]].reset_index(drop=True)):
            raise ValueError('Сохранённое разбиение не соответствует исходным данным')
    if train[COLUMNS + [TARGET]].isna().any().any() or set(train[TARGET]) != {0, 1}:
        raise ValueError('Некорректные признаки или метки')
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    curves, folds, assignments = [], [], []
    for fold, (tr, val) in enumerate(splitter.split(train[COLUMNS], train[TARGET]), 1):
        scaler = StandardScaler().fit(train.iloc[tr][COLUMNS])
        xtr, xval = scaler.transform(train.iloc[tr][COLUMNS]), scaler.transform(train.iloc[val][COLUMNS])
        ytr, yval = train.iloc[tr][TARGET].to_numpy(), train.iloc[val][TARGET].to_numpy()
        model = SGDClassifier(loss='log_loss', random_state=42)
        start = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            model.partial_fit(xtr, ytr, classes=np.array([0, 1]))
            row = {'fold': fold, 'epoch': epoch}
            for name, x, y in [('train', xtr, ytr), ('validation', xval, yval)]:
                prob = model.predict_proba(x)
                pred = model.predict(x)
                row.update({f'{name}_f1': f1_score(y, pred, zero_division=0), f'{name}_accuracy': accuracy_score(y, pred), f'{name}_log_loss': log_loss(y, prob, labels=[0, 1])})
            curves.append(row)
        folds.append({'fold': fold, 'f1': row['validation_f1'], 'accuracy': row['validation_accuracy'], 'log_loss': row['validation_log_loss'], 'seconds': time.perf_counter() - start})
        assignments.extend({'fold': fold, 'clean_row': int(i), 'role': role} for role, indices in [('train', tr), ('validation', val)] for i in train.iloc[indices].clean_row)
    curve = pd.DataFrame(curves)
    scores = pd.DataFrame(folds)
    curve.to_csv(output / 'curves.csv', index=False)
    scores.to_csv(output / 'fold_metrics.csv', index=False)
    pd.DataFrame(assignments).to_csv(output / 'folds.csv', index=False)
    (output / 'config.json').write_text(json.dumps({'seed': 42, 'epochs': EPOCHS, 'features': COLUMNS, 'model': model.get_params(), 'split': 'StratifiedKFold', 'n_splits': 5}, ensure_ascii=False, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    means = curve.groupby('epoch').mean(numeric_only=True)
    for ax, metric in zip(axes, ['f1', 'log_loss']):
        for name in ['train', 'validation']:
            ax.plot(means.index, means[f'{name}_{metric}'], label=name)
        ax.set_title(metric)
        ax.set_xlabel('epoch')
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'curves.png', dpi=150)
    plt.close(fig)
    print(scores.to_string(index=False))
    print(f"F1 mean={scores.f1.mean():.3f}, SD={scores.f1.std():.3f}")
    print(f"validation log loss: epoch 1={means.validation_log_loss.iloc[0]:.3f}, epoch {EPOCHS}={means.validation_log_loss.iloc[-1]:.3f}")


if __name__ == '__main__':
    main()
