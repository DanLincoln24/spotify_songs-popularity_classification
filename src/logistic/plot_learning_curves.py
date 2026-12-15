from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path('data/processed')
    curves = pd.concat([
        pd.read_csv(root / 'logistic_manual/curves.csv'),
        pd.read_csv(root / 'logistic_synthetic/curves.csv'),
    ], ignore_index=True)
    variants = {'base': 'База', 'manual': 'Ручная добавка', 'synthetic': 'Синтетика', 'combined': 'Обе добавки'}
    epochs = {1, 10, 25, 50, 100, 150, 200, 250, 300}
    expected = {(variant, fold, epoch) for variant in variants for fold in range(1, 6) for epoch in epochs}
    actual = set(zip(curves.variant, curves.fold, curves.epoch))
    if curves.duplicated(['variant', 'fold', 'epoch']).any() or actual != expected:
        raise ValueError('Ожидаются четыре варианта, пять фолдов и девять контрольных эпох')
    if curves[['train_loss', 'validation_loss']].isna().any().any():
        raise ValueError('Найдены пропущенные значения loss')

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (variant, name) in zip(axes.flat, variants.items()):
        grouped = curves[curves.variant == variant].groupby('epoch')[['train_loss', 'validation_loss']]
        mean, std = grouped.mean(), grouped.std()
        for column, label, color in [('train_loss', 'Train', 'tab:blue'), ('validation_loss', 'Validation', 'tab:orange')]:
            ax.plot(mean.index, mean[column], marker='o', markersize=3, label=label, color=color)
            ax.fill_between(mean.index, (mean[column] - std[column]).clip(lower=0), mean[column] + std[column], color=color, alpha=0.15)
        ax.set_title(name)
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Log loss')
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle('Средний log loss и стандартное отклонение по пяти фолдам')
    fig.tight_layout()
    output = Path('reports/figures/logistic_learning_curves.png')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f'График сохранён: {output}')


if __name__ == '__main__':
    main()
