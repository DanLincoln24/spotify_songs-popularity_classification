import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.model_selection import train_test_split

from src.eda.audit import load_and_audit
from src.data.prepare_base import FEATURES

COLUMNS = FEATURES[2:]
TARGET = "is_popular"
SEED = 42


def generate_synthetic(train, n_tvae=1500, n_noise=500, seed=SEED, epochs=1000):
    """Обучает один TVAE на переданном train и возвращает новые строки."""
    from sdv.metadata import Metadata
    from sdv.single_table import TVAESynthesizer
    import torch

    if n_tvae < 2 or n_noise < 0:
        raise ValueError("Укажите не менее двух строк TVAE и неотрицательное число аугментаций")
    if n_noise * 3 > n_tvae:
        raise ValueError("Аугментации не должны превышать четверть синтетики")
    data = train[COLUMNS + [TARGET]].copy()
    if set(data[TARGET].unique()) != {0, 1} or data.isna().any().any():
        raise ValueError("Требуются непустые данные двух классов без пропусков")
    data[TARGET] = data[TARGET].astype(str)
    metadata = Metadata.detect_from_dataframes(data={"tracks": data})
    metadata.update_column(column_name=TARGET, sdtype="categorical", table_name="tracks")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TVAESynthesizer(metadata, epochs=epochs, enable_gpu=False, enforce_min_max_values=True, enforce_rounding=False)
    model.fit({"tracks": data})
    desired = {0: n_tvae // 2, 1: n_tvae - n_tvae // 2}
    accepted = {0: [], 1: []}
    for _ in range(20):
        batch = model.sample(num_rows=max(n_tvae, 100))["tracks"]
        batch[TARGET] = pd.to_numeric(batch[TARGET], errors="coerce")
        for label in (0, 1):
            accepted[label].append(batch[batch[TARGET] == label])
        if all(sum(len(x) for x in accepted[label]) >= desired[label] for label in (0, 1)):
            break
    if any(sum(len(x) for x in accepted[label]) < desired[label] for label in (0, 1)):
        raise RuntimeError("TVAE не создал достаточного числа строк каждого класса")
    generated = pd.concat([pd.concat(accepted[label]).head(desired[label]) for label in (0, 1)], ignore_index=True)
    generated[TARGET] = generated[TARGET].astype(int)
    rng = np.random.default_rng(seed)
    augmented = []
    lower, upper = data[COLUMNS].min(), data[COLUMNS].max()
    std = data[COLUMNS].std().to_numpy()
    for label, amount in ((0, n_noise // 2), (1, n_noise - n_noise // 2)):
        rows = train[train[TARGET] == label]
        while amount:
            sample = rows.iloc[rng.integers(0, len(rows), size=amount)][COLUMNS].copy()
            sample += rng.normal(0, 0.01, sample.shape) * std
            valid = sample.ge(lower).all(axis=1) & sample.le(upper).all(axis=1)
            sample = sample[valid]
            sample[TARGET] = label
            augmented.append(sample)
            amount -= len(sample)
    noise = pd.concat(augmented, ignore_index=True) if augmented else generated.iloc[:0].copy()
    synthetic = pd.concat([generated, noise], ignore_index=True)
    synthetic["duration_ms"] = synthetic["duration_ms"].round().astype(int)
    synthetic["method"] = ["tvae"] * len(generated) + ["noise"] * len(noise)
    if synthetic[COLUMNS].isna().any().any():
        raise ValueError("Сгенерированы пропущенные значения")
    if synthetic.duplicated(COLUMNS).any() or not synthetic.merge(train, on=COLUMNS).empty:
        raise ValueError("Синтетика содержит дубликаты признаков")
    if not (synthetic[COLUMNS].ge(lower).all().all() and synthetic[COLUMNS].le(upper).all().all()):
        raise ValueError("Значения признаков вышли за границы train")
    return synthetic, model


def evaluate(real, synthetic):
    rows = []
    for label in (0, 1):
        a, b = real[real[TARGET] == label], synthetic[synthetic[TARGET] == label]
        for col in COLUMNS:
            ks = ks_2samp(a[col], b[col])
            mw = mannwhitneyu(a[col], b[col], alternative="two-sided")
            rows.append({"class": label, "feature": col, "ks_statistic": ks.statistic, "ks_pvalue": ks.pvalue, "mw_statistic": mw.statistic, "mw_pvalue": mw.pvalue})
    return pd.DataFrame(rows)


def run(output, epochs):
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    clean, audit = load_and_audit(None, TARGET, ["track_name", "artists"])
    train, test = train_test_split(clean, test_size=0.2, stratify=clean[TARGET], random_state=SEED)
    train, test = train.sort_index(), test.sort_index()
    synthetic, model = generate_synthetic(train, epochs=epochs)
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "train_real.csv", index_label="clean_row")
    test.to_csv(output / "test_real.csv", index_label="clean_row")
    synthetic.to_csv(output / "synthetic.csv", index=False)
    evaluate(train, synthetic).to_csv(output / "statistical_tests.csv", index=False)
    model.get_loss_values().to_csv(output / "tvae_loss.csv", index=False)
    (output / "metadata.json").write_text(json.dumps(model.get_metadata().to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    combined = pd.concat([train[COLUMNS], synthetic[COLUMNS]], ignore_index=True)
    values = StandardScaler().fit_transform(combined)
    projection = TSNE(n_components=2, random_state=SEED).fit_transform(values)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, label in zip(axes, (0, 1)):
        for kind, offset, frame in (("Реальные", 0, train), ("Синтетика", len(train), synthetic)):
            points = projection[offset:offset + len(frame)][frame[TARGET].to_numpy() == label]
            ax.scatter(points[:, 0], points[:, 1], s=6, alpha=0.4, label=kind)
        ax.set_title(f"Класс {label}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "tsne.png", dpi=160)
    plt.close(fig)
    summary = {"seed": SEED, "epochs": epochs, "clean_rows": audit["clean_rows"], "train_rows": len(train), "test_rows": len(test), "synthetic_rows": len(synthetic), "method_counts": synthetic.method.value_counts().to_dict(), "class_counts": {str(k): int(v) for k, v in synthetic[TARGET].value_counts().items()}}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic"))
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    run(args.output, args.epochs)
