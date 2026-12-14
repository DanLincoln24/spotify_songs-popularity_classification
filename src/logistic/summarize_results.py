import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import f1_score

from src.logistic.compare_synthetic import get_folds


NAMES = {'base': 'База', 'manual': '+ ручная', 'synthetic': '+ синтетика', 'combined': '+ обе добавки'}


def summarize_folds(scores):
    expected = {(variant, fold) for variant in NAMES for fold in range(1, 6)}
    if scores.duplicated(['variant', 'fold']).any() or set(zip(scores.variant, scores.fold)) != expected:
        raise ValueError('Ожидаются четыре варианта на пяти общих фолдах')
    if scores.f1.isna().any() or not scores.f1.between(0, 1).all():
        raise ValueError('Некорректные значения F1')
    result = scores.groupby('variant').f1.agg(['mean', 'std']).reindex(NAMES)
    margin = t.ppf(.975, 4) * result['std'] / np.sqrt(5)
    result['ci_low'] = result['mean'] - margin
    result['ci_high'] = result['mean'] + margin
    return result


def paired_bootstrap(predictions, test, n_bootstrap=10000, seed=42):
    if predictions.duplicated(['variant', 'clean_row']).any():
        raise ValueError('Повторяются предсказания для трека')
    if set(predictions.variant) != set(NAMES) or test.clean_row.duplicated().any():
        raise ValueError('Некорректные варианты или идентификаторы test')
    expected = test.set_index('clean_row')[TARGET_COLUMN].sort_index()
    predictions = predictions.sort_values(['variant', 'clean_row'])
    samples = {}
    for variant in NAMES:
        frame = predictions[predictions.variant == variant].set_index('clean_row').sort_index()
        if not frame.index.equals(expected.index) or not np.array_equal(frame.actual.to_numpy(), expected.to_numpy()):
            raise ValueError(f'Предсказания {variant} не соответствуют test')
        if not frame.predicted.isin([0, 1]).all():
            raise ValueError('Некорректные предсказания')
        samples[variant] = frame.predicted.to_numpy()
    y = expected.to_numpy()
    indices = np.random.default_rng(seed).integers(0, len(y), size=(n_bootstrap, len(y)))
    actual = y[indices]

    def bootstrap_f1(predicted):
        pred = predicted[indices]
        tp = ((actual == 1) & (pred == 1)).sum(axis=1)
        fp = ((actual == 0) & (pred == 1)).sum(axis=1)
        fn = ((actual == 1) & (pred == 0)).sum(axis=1)
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0)

    base = bootstrap_f1(samples['base'])
    rows = []
    for variant in NAMES:
        difference = bootstrap_f1(samples[variant]) - base
        low, high = np.quantile(difference, [0.025, 0.975])
        rows.append({'variant': variant, 'test_f1': f1_score(y, samples[variant], zero_division=0),
                     'delta_f1': f1_score(y, samples[variant], zero_division=0) - f1_score(y, samples['base'], zero_division=0),
                     'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows).set_index('variant')


TARGET_COLUMN = 'is_popular'


def main():
    root = Path('data/processed')
    _, splits = get_folds()
    assignments = pd.read_csv(root / 'logistic_manual/folds.csv')
    train = pd.read_csv(root / 'synthetic/train_real.csv')
    for fold, (tr, val) in enumerate(splits, 1):
        for role, indices in [('train', tr), ('validation', val)]:
            saved = assignments[(assignments.fold == fold) & (assignments.role == role)]
            if len(saved) != len(indices) or set(saved.clean_row) != set(train.iloc[indices].clean_row):
                raise ValueError('Сохранённые фолды не совпадают с текущими')
    scores = pd.concat([pd.read_csv(root / 'logistic_manual/fold_metrics.csv'),
                        pd.read_csv(root / 'logistic_synthetic/fold_metrics.csv')], ignore_index=True)
    folds = summarize_folds(scores)
    test = pd.read_csv(root / 'synthetic/test_real.csv')
    predictions = pd.read_csv(root / 'logistic_test/predictions.csv')
    test_results = paired_bootstrap(predictions, test)
    noise = pd.read_csv(root / 'logistic_robustness/noise_metrics.csv')
    if noise.duplicated(['variant', 'noise']).any() or set(zip(noise.variant, noise.noise)) != {(variant, level) for variant in NAMES for level in (0, 0.1, 0.2)}:
        raise ValueError('Отсутствуют результаты проверки шума')
    clean = noise[noise.noise == 0].set_index('variant').reindex(NAMES)
    if not np.allclose(clean.f1, test_results.test_f1):
        raise ValueError('Результаты проверки шума не соответствуют test')
    output = root / 'logistic_summary'
    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / 'fold_summary.csv', index_label='variant')
    test_results.to_csv(output / 'test_differences.csv', index_label='variant')
    (output / 'config.json').write_text(json.dumps({'bootstrap_samples': 10000, 'bootstrap_seed': 42, 'bootstrap_unit': 'test track', 'confidence': 0.95, 'fold_interval': 't, df=4; descriptive'}, indent=2), encoding='utf-8')
    lines = ['# Сравнение логистической регрессии', '', '| Данные | F1 по фолдам: среднее ± SD | Ориентировочный 95% интервал | F1 на test | Разница с базой на test [95% интервал] |', '| --- | ---: | ---: | ---: | ---: |']
    for variant, name in NAMES.items():
        f, result = folds.loc[variant], test_results.loc[variant]
        delta = '—' if variant == 'base' else f'{result.delta_f1:+.3f} [{result.ci_low:+.3f}; {result.ci_high:+.3f}]'
        lines.append(f'| {name} | {f["mean"]:.3f} ± {f["std"]:.3f} | [{f.ci_low:.3f}; {f.ci_high:.3f}] | {result.test_f1:.3f} | {delta} |')
    base_f1 = test_results.loc['base', 'test_f1']
    best_added = test_results.drop(index='base').test_f1.max()
    conclusion = 'ни один обогащённый вариант не улучшил F1 относительно базы' if best_added <= base_f1 else 'хотя бы один обогащённый вариант улучшил F1 относительно базы'
    lines += ['', f'На этом test {conclusion}. При одном шумовом возмущении 20% F1 находился в диапазоне {noise[noise.noise == 0.2].f1.min():.3f}–{noise[noise.noise == 0.2].f1.max():.3f}; этого недостаточно для вывода о превосходстве по устойчивости.',
              '', 'Интервалы по фолдам: t-интервалы по пяти значениям, ориентировочные из-за зависимости фолдов и подбора настроек на них. Интервалы разницы на test: парный бутстрэп по трекам, 10 000 выборок, seed 42; не учитывает зависимость треков и вариативность обучения.',
              '', 'При кросс-валидации генератор синтетики видел проверочные фолды, оценки могут быть смещены. Test генератор не видел; ручные и исходные метки определены по разным критериям.', '']
    Path('reports/logistic_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print(folds.to_string())
    print(test_results.to_string())


if __name__ == '__main__':
    main()
