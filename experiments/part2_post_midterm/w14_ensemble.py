"""W14 Bagging and AdaBoost HAR experiment (no official test reads).

Run: python -m experiments.part2_post_midterm.w14_ensemble
Compares single trees, Bagging (with OOB), Random Forest, and AdaBoost (depth 1 and 3).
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
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from src.data import load_data, RAW_DIR
from experiments.part2_post_midterm.w10_svm import metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/w14_ensemble'
BAG_GRID = (5, 15, 30)
BOOST_GRID = (10, 25, 50, 100)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_out(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(name, family, depth, n_est, clf, X_fit, y_fit, X_val, y_val, predictions):
    t0 = perf_counter()
    clf.fit(X_fit, y_fit)
    fit_sec = perf_counter() - t0
    fit_m = metrics(y_fit, clf.predict(X_fit))

    t0 = perf_counter()
    pred = clf.predict(X_val)
    pred_sec = perf_counter() - t0
    val_m = metrics(y_val, pred)

    for idx, p in enumerate(pred):
        predictions.append({
            'row': idx,
            'model': name,
            'true_label': int(y_val[idx]),
            'prediction': int(p),
        })

    oob = getattr(clf, 'oob_score_', None)
    return {
        'model': name,
        'family': family,
        'base_depth': 'none' if depth is None else depth,
        'n_estimators': n_est,
        'fit_macro_f1': fit_m['macro_f1'],
        'validation_macro_f1': val_m['macro_f1'],
        'validation_accuracy': val_m['accuracy'],
        'oob_accuracy': '' if oob is None else float(oob),
        'fit_seconds': fit_sec,
        'pred_seconds': pred_sec,
    }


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

    X_fit, y_fit = X[fit], y[fit]
    X_val, y_val = X[val], y[val]

    predictions, rows = [], []

    # 1. Single base trees
    for depth, name in [(1, 'single_stump_d1'), (3, 'single_tree_d3'), (None, 'single_tree_full')]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        rows.append(evaluate(name, 'single_tree', depth, 1, clf, X_fit, y_fit, X_val, y_val, predictions))
        print(f'Done {name}: F1={rows[-1]["validation_macro_f1"]:.4f} ({rows[-1]["fit_seconds"]:.1f}s)', flush=True)

    # 2. Bagging with full trees (variance reduction + OOB)
    for m in BAG_GRID:
        bag = BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=None, random_state=42),
            n_estimators=m,
            oob_score=True,
            random_state=42,
        )
        rows.append(evaluate(f'bagging_full_{m}', 'bagging', None, m, bag, X_fit, y_fit, X_val, y_val, predictions))
        print(f'Done bagging_full_{m}: F1={rows[-1]["validation_macro_f1"]:.4f} OOB={rows[-1]["oob_accuracy"]:.4f} ({rows[-1]["fit_seconds"]:.1f}s)', flush=True)

    # 3. Random Forest reference (feature subsampling + OOB)
    rf = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=42)
    rows.append(evaluate('rf_50', 'random_forest', None, 50, rf, X_fit, y_fit, X_val, y_val, predictions))
    print(f'Done rf_50: F1={rows[-1]["validation_macro_f1"]:.4f} ({rows[-1]["fit_seconds"]:.1f}s)', flush=True)

    # 4. AdaBoost with depth=1 stumps and depth=3 trees (single fit + staged_predict)
    max_m = max(BOOST_GRID)
    grid_set = set(BOOST_GRID)
    for depth in (1, 3):
        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth, random_state=42),
            n_estimators=max_m,
            learning_rate=1.0,
            random_state=42,
        )
        t0 = perf_counter()
        clf.fit(X_fit, y_fit)
        fit_sec = perf_counter() - t0
        fit_preds = {i + 1: p for i, p in enumerate(clf.staged_predict(X_fit)) if (i + 1) in grid_set}
        t0 = perf_counter()
        val_preds = {i + 1: p for i, p in enumerate(clf.staged_predict(X_val)) if (i + 1) in grid_set}
        pred_sec = perf_counter() - t0
        for m in BOOST_GRID:
            name = f'adaboost_d{depth}_{m}'
            fit_m = metrics(y_fit, fit_preds[m])
            val_m = metrics(y_val, val_preds[m])
            for idx, p in enumerate(val_preds[m]):
                predictions.append({'row': idx, 'model': name, 'true_label': int(y_val[idx]), 'prediction': int(p)})
            rows.append({
                'model': name,
                'family': f'adaboost_d{depth}',
                'base_depth': depth,
                'n_estimators': m,
                'fit_macro_f1': fit_m['macro_f1'],
                'validation_macro_f1': val_m['macro_f1'],
                'validation_accuracy': val_m['accuracy'],
                'oob_accuracy': '',
                'fit_seconds': fit_sec,
                'pred_seconds': pred_sec,
            })
            print(f'Done {name}: F1={val_m["macro_f1"]:.4f} ({fit_sec:.1f}s)', flush=True)

    audit = {
        'date': '2026-11-30',
        'test_loaded': False,
        'split_seed': 42,
        'fit_subjects': old['fit_subjects'],
        'validation_subjects': old['validation_subjects'],
        'fit_rows': len(fit),
        'validation_rows': len(val),
        'input_sha256': hashes,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__},
        'source_sha256': {'experiment': sha(__file__)},
        'bagging_grid': list(BAG_GRID),
        'adaboost_grid': list(BOOST_GRID),
        'scaling': 'none (tree-based learners are invariant to monotone feature scaling)',
        'limitations': [
            'Reused validation holdout; no unbiased final estimate',
            'Single random seed (42) and single-run timings',
            'Overlapping windows are correlated; OOB accuracy is optimistic across windows of the same subject',
            'Historical official-test exposure remains as previously documented',
        ],
        'runs': rows,
    }

    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    csv_out('metrics.csv', rows)
    csv_out('predictions.csv', predictions)

    # Plot validation Macro-F1 vs ensemble size
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bag_rows = [r for r in rows if r['family'] == 'bagging']
    ada1_rows = [r for r in rows if r['family'] == 'adaboost_d1']
    ada3_rows = [r for r in rows if r['family'] == 'adaboost_d3']
    tree_full = next(r['validation_macro_f1'] for r in rows if r['model'] == 'single_tree_full')
    rf_val = next(r['validation_macro_f1'] for r in rows if r['model'] == 'rf_50')

    ax.plot([r['n_estimators'] for r in bag_rows], [r['validation_macro_f1'] for r in bag_rows],
            marker='o', label='Bagging (full tree)')
    ax.plot([r['n_estimators'] for r in ada1_rows], [r['validation_macro_f1'] for r in ada1_rows],
            marker='s', label='AdaBoost (depth=1 stump)')
    ax.plot([r['n_estimators'] for r in ada3_rows], [r['validation_macro_f1'] for r in ada3_rows],
            marker='^', label='AdaBoost (depth=3 tree)')
    ax.axhline(tree_full, color='gray', linestyle='--', label=f'Single full tree ({tree_full:.4f})')
    ax.axhline(rf_val, color='tab:green', linestyle=':', label=f'Random Forest 50 ({rf_val:.4f})')

    ax.set_xlabel('Number of Estimators (M)')
    ax.set_ylabel('Validation Macro-F1')
    ax.set_title('W14 HAR: Bagging vs AdaBoost Ensemble Size')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'ensemble_sensitivity.png', dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: r['validation_macro_f1'])
    report = [
        '# W14 HAR Ensemble Experiment Report',
        '',
        f'Best tested model: `{best["model"]}` with validation Macro-F1 = {best["validation_macro_f1"]:.6f} '
        f'(Accuracy = {best["validation_accuracy"]:.6f}).',
        '',
        '## Summary',
        f'- Single stump (depth=1): Macro-F1 = {rows[0]["validation_macro_f1"]:.6f}',
        f'- Single tree (depth=3): Macro-F1 = {rows[1]["validation_macro_f1"]:.6f}',
        f'- Single full tree: Macro-F1 = {rows[2]["validation_macro_f1"]:.6f}',
        f'- Bagging (30 full trees): Macro-F1 = {bag_rows[-1]["validation_macro_f1"]:.6f}, '
        f'OOB acc = {bag_rows[-1]["oob_accuracy"]:.6f}',
        f'- Random Forest (50 trees): Macro-F1 = {rf_val:.6f}',
        f'- AdaBoost (100 stumps, depth=1): Macro-F1 = {ada1_rows[-1]["validation_macro_f1"]:.6f}',
        f'- AdaBoost (100 trees, depth=3): Macro-F1 = {ada3_rows[-1]["validation_macro_f1"]:.6f}',
    ]
    (OUT / 'REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('W14 ensemble experiment completed.')


if __name__ == '__main__':
    run()
