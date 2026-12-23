import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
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
    merged = build_dataset(root / 'interim/datasets/base_with_unlabeled.csv', root / 'annotations/reconciliation/comparison.csv', root / 'annotations/reconciliation/conflicts.csv')
    manual = merged.loc[merged.source == 'reccobeats'].copy()
    base = merged.loc[merged.source == 'base'].copy()
    for frame in (manual, base):
        for col in ('track_name', 'artists'):
            frame[col + '_key'] = frame[col].astype('string').str.normalize('NFKC').str.strip().str.casefold()
    if len(manual.merge(base, on=['track_name_key', 'artists_key'])) or len(manual.merge(base, on=COLUMNS)):
        raise ValueError('Пересечение ручной добавки и базы')
    if synthetic.method.value_counts().to_dict() != {'tvae': 1500, 'noise': 500} or synthetic[COLUMNS + [TARGET]].isna().any().any():
        raise ValueError('Некорректная синтетика')
    rng = np.random.default_rng(42)
    unit_noise = rng.normal(size=(len(test), len(COLUMNS))) * train[COLUMNS].std().to_numpy()
    noisy = {level: pd.DataFrame(test[COLUMNS].to_numpy() + level * unit_noise, columns=COLUMNS) for level in (0, 0.1, 0.2)}
    out = root / 'processed/logistic_robustness'
    out.mkdir(parents=True, exist_ok=True)
    results, costs = [], []
    process = psutil.Process(os.getpid())
    for variant in ('base', 'manual', 'synthetic', 'combined'):
        parts = [train[COLUMNS + [TARGET]]]
        if variant in ('manual', 'combined'):
            parts.append(manual[COLUMNS + [TARGET]])
        if variant in ('synthetic', 'combined'):
            parts.append(synthetic[COLUMNS + [TARGET]])
        fit = pd.concat(parts, ignore_index=True)
        stop = threading.Event()
        samples = [process.memory_info().rss]
        def sample_memory():
            while not stop.wait(0.005):
                samples.append(process.memory_info().rss)
        thread = threading.Thread(target=sample_memory)
        start = time.perf_counter()
        thread.start()
        try:
            scaler = StandardScaler().fit(fit[COLUMNS])
            xtr = scaler.transform(fit[COLUMNS])
            model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.001, random_state=42)
            for _ in range(EPOCHS):
                model.partial_fit(xtr, fit[TARGET].to_numpy(), classes=np.array([0, 1]))
            samples.append(process.memory_info().rss)
        finally:
            stop.set()
            thread.join()
        costs.append({'variant': variant, 'train_rows': len(fit), 'seconds': time.perf_counter() - start, 'peak_rss_mib': max(samples) / 2**20})
        for level, frame in noisy.items():
            pred = model.predict(scaler.transform(frame))
            results.append({'variant': variant, 'noise': level, 'f1': f1_score(test[TARGET], pred), 'accuracy': accuracy_score(test[TARGET], pred)})
    noise = pd.DataFrame(results)
    cost = pd.DataFrame(costs)
    reference = pd.read_csv(root / 'processed/logistic_test/metrics.csv').set_index('variant')
    clean = noise[noise.noise == 0].set_index('variant')
    if not np.allclose(clean.loc[reference.index, 'f1'], reference.f1, atol=1e-12):
        raise ValueError('Чистые результаты не совпадают с итоговой проверкой')
    noise.to_csv(out / 'noise_metrics.csv', index=False)
    cost.to_csv(out / 'resources.csv', index=False)
    (out / 'config.json').write_text(json.dumps({'noise_seed': 42, 'noise_levels': [0, 0.1, 0.2], 'noise_scale': 'standard deviation of each feature in base train', 'epochs': EPOCHS, 'eta0': 0.001, 'rss_sampling_ms': 5, 'platform': platform.platform(), 'cpu': platform.processor(), 'python': platform.python_version()}, ensure_ascii=False, indent=2), encoding='utf-8')
    fold = pd.concat([pd.read_csv(root / 'processed/logistic_manual/fold_metrics.csv'), pd.read_csv(root / 'processed/logistic_synthetic/fold_metrics.csv')])
    names = {'base': 'База', 'manual': '+ ручная', 'synthetic': '+ синтетика', 'combined': '+ обе'}
    lines = ['# Устойчивость и затраты', '', 'Шум: нормальный, 0%, 10% и 20% стандартного отклонения каждого признака базового train; одинаковые возмущения test для всех моделей, seed 42. Ограничения диапазонов не применялись.', '', '| Данные | F1 чистый | F1 при 10% | F1 при 20% | SD F1 по фолдам | Время, с | Пик RSS, МиБ |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for variant, name in names.items():
        values = noise[noise.variant == variant].set_index('noise').f1
        row = cost.set_index('variant').loc[variant]
        sd = fold[fold.variant == variant].f1.std()
        lines.append(f'| {name} | {values[0]:.3f} | {values[0.1]:.3f} | {values[0.2]:.3f} | {sd:.3f} | {row.seconds:.2f} | {row.peak_rss_mib:.1f} |')
    lines += ['', 'Результаты относятся к одной реализации шума; улучшение при шуме само по себе не доказывает устойчивость. RSS — приблизительный пик памяти всего процесса, выборка каждые 5 мс; варианты измерены последовательно, поэтому значения включают общие данные и память предыдущих запусков. Время включает стандартизацию и обучение на CPU, без генерации данных.', '', 'Шум — модельное искажение, а не измеренный шум Spotify. При кросс-валидации генератор видел проверочные фолды; test при обучении генератора не использовался.', '']
    Path('reports/logistic/robustness.md').write_text('\n'.join(lines), encoding='utf-8')
    print(noise.to_string(index=False))
    print(cost.to_string(index=False))


if __name__ == '__main__':
    main()
