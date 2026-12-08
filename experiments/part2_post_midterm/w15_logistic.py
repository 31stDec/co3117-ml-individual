"""W15 Softmax Regression (from scratch vs sklearn) and Generative vs Discriminative HAR synthesis.

Run: python -m experiments.part2_post_midterm.w15_logistic
No official test reads; uses the standard W10-W14 subject-held-out split.
"""
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from src.data import load_data, RAW_DIR
from src.from_scratch.logistic import SoftmaxRegression
from experiments.part2_post_midterm.w10_svm import metrics, LABELS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/w15_logistic'
REG_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_out(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, subjects = load_data('train')
    fit, val = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, y, subjects))
    assert not set(subjects[fit]) & set(subjects[val])

    old = json.loads((ROOT / 'results/w10_svm/audit.json').read_text())
    hashes = {name: sha(RAW_DIR / 'UCI HAR Dataset/train' / name)
              for name in ('X_train.txt', 'y_train.txt', 'subject_train.txt')}
    assert hashes == old['input_sha256']
    assert sorted(map(int, np.unique(subjects[fit]))) == old['fit_subjects']
    assert sorted(map(int, np.unique(subjects[val]))) == old['validation_subjects']

    scaler = StandardScaler().fit(X[fit])
    A, B = scaler.transform(X[fit]), scaler.transform(X[val])
    y_fit, y_val = y[fit], y[val]

    rows, predictions = [], []

    # 1. From-scratch SoftmaxRegression L2 sweep
    for reg in REG_GRID:
        model = SoftmaxRegression(lr=0.1, reg=reg, max_iter=500, seed=42)
        t0 = perf_counter()
        model.fit(A, y_fit)
        fit_sec = perf_counter() - t0
        t0 = perf_counter()
        proba = model.predict_proba(B)
        pred = model.predict(B)
        pred_sec = perf_counter() - t0
        m = metrics(y_val, pred)
        val_nll = float(log_loss(y_val, proba, labels=LABELS))
        name = f'own_softmax_reg_{reg}'
        rows.append({
            'model': name,
            'family': 'discriminative_own',
            'reg': reg,
            'validation_macro_f1': m['macro_f1'],
            'validation_accuracy': m['accuracy'],
            'validation_log_loss': val_nll,
            'fit_seconds': fit_sec,
            'pred_seconds': pred_sec,
        })
        for idx, p in enumerate(pred):
            predictions.append({'row': idx, 'model': name, 'true_label': int(y_val[idx]), 'prediction': int(p)})

    # 2. sklearn LogisticRegression reference (C=1.0, lbfgs)
    sk_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    t0 = perf_counter()
    sk_lr.fit(A, y_fit)
    fit_sec = perf_counter() - t0
    t0 = perf_counter()
    proba = sk_lr.predict_proba(B)
    pred = sk_lr.predict(B)
    pred_sec = perf_counter() - t0
    m = metrics(y_val, pred)
    rows.append({
        'model': 'sklearn_logistic_C1',
        'family': 'discriminative_ref',
        'reg': 'C=1.0',
        'validation_macro_f1': m['macro_f1'],
        'validation_accuracy': m['accuracy'],
        'validation_log_loss': float(log_loss(y_val, proba, labels=LABELS)),
        'fit_seconds': fit_sec,
        'pred_seconds': pred_sec,
    })
    for idx, p in enumerate(pred):
        predictions.append({'row': idx, 'model': 'sklearn_logistic_C1', 'true_label': int(y_val[idx]), 'prediction': int(p)})

    # 3. Generative references on the exact same split: GaussianNB and LDA
    for name, clf in [
        ('generative_gnb', GaussianNB(var_smoothing=1e-9)),
        ('generative_lda_svd', LinearDiscriminantAnalysis(solver='svd')),
    ]:
        t0 = perf_counter()
        clf.fit(A, y_fit)
        fit_sec = perf_counter() - t0
        t0 = perf_counter()
        proba = clf.predict_proba(B)
        pred = clf.predict(B)
        pred_sec = perf_counter() - t0
        m = metrics(y_val, pred)
        rows.append({
            'model': name,
            'family': 'generative_ref',
            'reg': 'none',
            'validation_macro_f1': m['macro_f1'],
            'validation_accuracy': m['accuracy'],
            'validation_log_loss': float(log_loss(y_val, proba, labels=LABELS)),
            'fit_seconds': fit_sec,
            'pred_seconds': pred_sec,
        })
        for idx, p in enumerate(pred):
            predictions.append({'row': idx, 'model': name, 'true_label': int(y_val[idx]), 'prediction': int(p)})

    audit = {
        'date': '2026-12-08',
        'test_loaded': False,
        'split_seed': 42,
        'fit_subjects': old['fit_subjects'],
        'validation_subjects': old['validation_subjects'],
        'fit_rows': len(fit),
        'validation_rows': len(val),
        'input_sha256': hashes,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__},
        'source_sha256': {'own_logistic': sha(ROOT / 'src/from_scratch/logistic.py'), 'experiment': sha(__file__)},
        'reg_grid': list(REG_GRID),
        'limitations': [
            'Reused validation holdout; no unbiased final estimate',
            'Single-run timings and fixed batch GD hyperparameters (lr=0.1, max_iter=500)',
            'Overlapping windows are correlated',
            'Historical official-test exposure remains as previously documented',
        ],
        'runs': rows,
    }

    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    csv_out('metrics.csv', rows)
    csv_out('predictions.csv', predictions)

    # Plot Macro-F1 and Log-Loss comparison
    own_rows = [r for r in rows if r['family'] == 'discriminative_own']
    best_own = max(own_rows, key=lambda r: r['validation_macro_f1'])
    sk_row = next(r for r in rows if r['model'] == 'sklearn_logistic_C1')
    gnb_row = next(r for r in rows if r['model'] == 'generative_gnb')
    lda_row = next(r for r in rows if r['model'] == 'generative_lda_svd')

    labels_plot = ['GaussianNB\n(Gen)', 'LDA\n(Gen)', f'Own Softmax\n(reg={best_own["reg"]})', 'sklearn LR\n(Disc)']
    f1_vals = [gnb_row['validation_macro_f1'], lda_row['validation_macro_f1'],
               best_own['validation_macro_f1'], sk_row['validation_macro_f1']]
    colors = ['#dd8452', '#dd8452', '#4c72b0', '#4c72b0']

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    bars = ax.bar(labels_plot, f1_vals, color=colors, width=0.55)
    for bar, val_f1 in zip(bars, f1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val_f1 + 0.012, f'{val_f1:.4f}', ha='center', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Validation Macro-F1')
    ax.set_title('W15 HAR: Generative vs Discriminative Linear Models')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'gen_vs_disc.png', dpi=150)
    plt.close(fig)

    report = [
        '# W15 HAR Logistic Regression & Generative vs Discriminative Report',
        '',
        f'Best from-scratch SoftmaxRegression: `{best_own["model"]}` '
        f'(Macro-F1 = {best_own["validation_macro_f1"]:.6f}, Log-Loss = {best_own["validation_log_loss"]:.4f}).',
        f'sklearn LogisticRegression (C=1.0): Macro-F1 = {sk_row["validation_macro_f1"]:.6f}, '
        f'Log-Loss = {sk_row["validation_log_loss"]:.4f}.',
        f'Generative LDA (SVD): Macro-F1 = {lda_row["validation_macro_f1"]:.6f}, '
        f'Log-Loss = {lda_row["validation_log_loss"]:.4f}.',
        f'Generative GaussianNB: Macro-F1 = {gnb_row["validation_macro_f1"]:.6f}, '
        f'Log-Loss = {gnb_row["validation_log_loss"]:.4f}.',
    ]
    (OUT / 'REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('W15 logistic experiment completed.')


if __name__ == '__main__':
    run()
