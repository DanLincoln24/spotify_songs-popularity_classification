import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.logistic import CHECKPOINTS, EPOCHS
from src.eda.audit import load_and_audit
from src.synthetic.generate import COLUMNS, TARGET


def main():
    output = Path('data/processed/baseline_tuning')
    output.mkdir(parents=True, exist_ok=True)
    clean, _ = load_and_audit(None, TARGET, ['track_name', 'artists'])
    train = pd.read_csv('data/processed/synthetic/train_real.csv')
    test = pd.read_csv('data/processed/synthetic/test_real.csv')
    for frame in (train, test):
        if frame.clean_row.duplicated().any() or not clean.iloc[frame.clean_row][COLUMNS + [TARGET]].reset_index(drop=True).equals(frame[COLUMNS + [TARGET]].reset_index(drop=True)):
            raise ValueError('Сохранённое разбиение не соответствует исходным данным')
    if set(train.clean_row) & set(test.clean_row) or set(train.clean_row) | set(test.clean_row) != set(range(len(clean))):
        raise ValueError('Некорректное разбиение')
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train[COLUMNS], train[TARGET]))
    curves, predictions, metrics = [], [], []
    for rate in (0.001, 0.01, 0.1):
        for fold, (tr, val) in enumerate(splits, 1):
            scaler = StandardScaler().fit(train.iloc[tr][COLUMNS])
            xtr, xval = scaler.transform(train.iloc[tr][COLUMNS]), scaler.transform(train.iloc[val][COLUMNS])
            ytr, yval = train.iloc[tr][TARGET].to_numpy(), train.iloc[val][TARGET].to_numpy()
            model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=rate, random_state=42)
            for epoch in range(1, EPOCHS + 1):
                model.partial_fit(xtr, ytr, classes=np.array([0, 1]))
                if epoch in CHECKPOINTS:
                    curves.append({'rate': rate, 'fold': fold, 'epoch': epoch, 'train_loss': log_loss(ytr, model.predict_proba(xtr)), 'validation_loss': log_loss(yval, model.predict_proba(xval))})
            probs = model.predict_proba(xval)[:, 1]
            pred = model.predict(xval)
            metrics.append({'rate': rate, 'fold': fold, 'f1': f1_score(yval, pred), 'accuracy': accuracy_score(yval, pred), 'log_loss': log_loss(yval, probs)})
            predictions.extend({'rate': rate, 'fold': fold, 'clean_row': int(i), 'actual': int(y), 'predicted': int(p), 'probability': float(prob)} for i, y, p, prob in zip(train.iloc[val].clean_row, yval, pred, probs))
    scores, pred, curve = pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(curves)
    scores.to_csv(output / 'fold_metrics.csv', index=False)
    pred.to_csv(output / 'predictions.csv', index=False)
    curve.to_csv(output / 'curves.csv', index=False)
    summary = scores.groupby('rate').agg(f1=('f1', 'mean'), f1_sd=('f1', 'std'), accuracy=('accuracy', 'mean'), log_loss=('log_loss', 'mean'))
    selected = float(summary.log_loss.idxmin())
    chosen = pred[pred.rate == selected]
    matrix = confusion_matrix(chosen.actual, chosen.predicted, labels=[0, 1])
    precision, recall, f1, support = precision_recall_fscore_support(chosen.actual, chosen.predicted, labels=[0, 1], zero_division=0)
    (output / 'config.json').write_text(json.dumps({'rates': [0.001, 0.01, 0.1], 'epochs': EPOCHS, 'seed': 42, 'selection': 'lowest mean validation log loss', 'selected_rate': selected, 'features': COLUMNS}, indent=2), encoding='utf-8')
    print(summary.to_string())
    print(f'\nselected rate={selected}; confusion matrix (actual rows 0,1; predicted columns 0,1):\n{matrix}')
    for label in (0, 1):
        print(f'class {label}: precision={precision[label]:.3f}, recall={recall[label]:.3f}, f1={f1[label]:.3f}, support={support[label]}')
    print('\nmean validation loss by epoch:')
    print(curve[curve.rate == selected].groupby('epoch').validation_loss.mean().to_string())


if __name__ == '__main__':
    main()
