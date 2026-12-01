"""Development-only experiments for the early paper draft.

Uses the baseline checkpoint's exact mixture assignments. Never evaluates test.
Run: python run_draft_experiments.py
"""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results'
ALPHAS = np.logspace(-4, 4, 9)
KS = list(range(1, 51))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p)**2)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = BASE / 'data' / 'Concrete_Data.xls'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4'
    raw = pd.read_excel(source, engine='xlrd')
    raw.index += 1
    manifest = pd.read_csv(BASE / 'data' / 'split_manifest.csv')
    dev = manifest.loc[manifest.split == 'development'].reset_index(drop=True)
    test = manifest.loc[manifest.split == 'test']
    assert len(dev) == 810 and len(test) == 195
    assert set(dev.mixture_id).isdisjoint(set(test.mixture_id))
    assert manifest.groupby('mixture_id')['split'].nunique().max() == 1
    assert dev.groupby('mixture_id')['cv_fold'].nunique().max() == 1
    # Only development inputs and targets are extracted for model operations.
    rows = raw.loc[dev.source_row]
    X, y = rows.iloc[:, :8].to_numpy(float), rows.iloc[:, 8].to_numpy(float)
    g = dev.mixture_id.to_numpy()
    folds = [(np.flatnonzero(dev.cv_fold.to_numpy() != f), np.flatnonzero(dev.cv_fold.to_numpy() == f)) for f in range(1, 6)]
    poly = Pipeline([('poly', PolynomialFeatures(include_bias=False)),
                     ('scale', StandardScaler()), ('ridge', Ridge())])
    knn = Pipeline([('scale', StandardScaler()),
                    ('knn', KNeighborsRegressor(weights='uniform', algorithm='brute', n_jobs=1))])
    scores, predictions, curves, selected = [], [], [], []

    def record(name, fold, train, valid, fitted, params):
        p = fitted.predict(X[valid])
        scores.append({'model': name, 'fold': fold,
                       'train_rmse_mpa': rmse(y[train], fitted.predict(X[train])),
                       'cv_rmse_mpa': rmse(y[valid], p), **params})
        predictions.extend({'model': name, 'fold': fold, 'source_row': int(dev.source_row.iloc[i]),
                            'mixture_id': int(g[i]), 'actual_mpa': float(y[i]),
                            'predicted_mpa': float(value)} for i, value in zip(valid, p))

    with threadpool_limits(limits=1):
        for fold, (train, valid) in enumerate(folds, start=1):
            assert set(g[train]).isdisjoint(set(g[valid]))
            inner = list(GroupKFold(5).split(X[train], y[train], g[train]))
            for it, iv in inner:
                assert set(g[train][it]).isdisjoint(set(g[train][iv]))
            search = GridSearchCV(poly, {'poly__degree': [1, 2, 3], 'ridge__alpha': ALPHAS},
                                  cv=inner, scoring='neg_mean_squared_error', refit=False, n_jobs=1)
            search.fit(X[train], y[train])
            values, candidates = search.cv_results_['mean_test_score'], search.cv_results_['params']
            fits = {}
            for degree in [1, 2, 3]:
                eligible = [i for i, p in enumerate(candidates) if p['poly__degree'] == degree]
                idx = max(eligible, key=lambda i: values[i])
                p = candidates[idx]
                fitted = clone(poly).set_params(**p).fit(X[train], y[train])
                fits[degree] = fitted
                record(f'Polynomial degree {degree}', fold, train, valid, fitted,
                       {'degree': degree, 'alpha': float(p['ridge__alpha']), 'k': None})
            best_idx = int(np.argmax(values))
            p = candidates[best_idx]
            record('Polynomial family (nested)', fold, train, valid, fits[p['poly__degree']],
                   {'degree': int(p['poly__degree']), 'alpha': float(p['ridge__alpha']), 'k': None})
            selected.append({'fold': fold, 'family': 'polynomial', **p})

            ksearch = GridSearchCV(knn, {'knn__n_neighbors': KS}, cv=inner,
                                   scoring='neg_mean_squared_error', n_jobs=1)
            ksearch.fit(X[train], y[train])
            record('kNN family (nested)', fold, train, valid, ksearch.best_estimator_,
                   {'degree': None, 'alpha': None, 'k': int(ksearch.best_params_['knn__n_neighbors'])})
            selected.append({'fold': fold, 'family': 'knn', **ksearch.best_params_})
            # Fixed-k tuning curves, on exactly the same outer mixture folds.
            # The minimum of this curve is not used as a held-out performance estimate.
            scaler = StandardScaler().fit(X[train])
            xt, xv = scaler.transform(X[train]), scaler.transform(X[valid])
            neighbors = KNeighborsRegressor(n_neighbors=50, algorithm='brute', n_jobs=1).fit(xt, y[train])
            for k in KS:
                # Query each k directly, matching GridSearchCV tie handling.
                # Truncating one 50-neighbor query can choose different tied rows.
                neighbors.set_params(n_neighbors=k)
                curves.append({'fold': fold, 'k': k, 'flexibility': 1/k,
                               'train_rmse_mpa': rmse(y[train], neighbors.predict(xt)),
                               'cv_rmse_mpa': rmse(y[valid], neighbors.predict(xv))})
            print(f'Completed outer fold {fold}/5', flush=True)
        final_poly = GridSearchCV(poly, {'poly__degree': [1, 2, 3], 'ridge__alpha': ALPHAS},
                                  cv=folds, scoring='neg_mean_squared_error', n_jobs=1)
        final_poly.fit(X, y)
        final_knn = GridSearchCV(knn, {'knn__n_neighbors': KS}, cv=folds,
                                 scoring='neg_mean_squared_error', n_jobs=1)
        final_knn.fit(X, y)

    score_frame, pred_frame, curve_frame = pd.DataFrame(scores), pd.DataFrame(predictions), pd.DataFrame(curves)
    baseline = pd.read_csv(BASE / 'data' / 'baseline_fold_scores.csv')
    old_ridge = baseline.loc[baseline.model == 'Ridge (nested CV)'].sort_values('fold').cv_rmse_mpa.to_numpy()
    new_ridge = score_frame.loc[score_frame.model == 'Polynomial degree 1'].sort_values('fold').cv_rmse_mpa.to_numpy()
    assert np.allclose(old_ridge, new_ridge, atol=1e-10)
    summary = []
    all_scores = pd.concat([baseline.loc[baseline.model.isin(['Training mean', 'Linear regression'])], score_frame], ignore_index=True)
    for name, frame in all_scores.groupby('model', sort=False):
        v = frame.cv_rmse_mpa.to_numpy()
        summary.append({'model': name, 'mean_cv_rmse_mpa': float(v.mean()),
                        'fold_sd_mpa': float(v.std(ddof=1)), 'fold_se_mpa': float(v.std(ddof=1)/np.sqrt(5)),
                        'mean_train_rmse_mpa': float(frame.train_rmse_mpa.mean())})
    assert set(pred_frame.source_row) == set(dev.source_row)
    assert set(pred_frame.source_row).isdisjoint(set(test.source_row))
    assert not pred_frame.duplicated(['model', 'source_row']).any()
    assert len(pred_frame) == 5 * len(dev)
    all_scores.to_csv(OUT / 'fold_scores.csv', index=False)
    pred_frame.to_csv(OUT / 'oof_predictions.csv', index=False)
    curve_frame.to_csv(OUT / 'knn_flexibility.csv', index=False)
    pd.DataFrame(summary).to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(selected).to_csv(OUT / 'nested_selections.csv', index=False)
    pd.DataFrame(final_poly.cv_results_).drop(columns=['params']).to_csv(OUT / 'polynomial_grid.csv', index=False)
    pd.DataFrame(final_knn.cv_results_).drop(columns=['params']).to_csv(OUT / 'knn_grid.csv', index=False)
    # Verify every plotted validation score against a separate pipeline grid search.
    for idx, params in enumerate(final_knn.cv_results_['params']):
        k = params['knn__n_neighbors']
        for fold in range(1, 6):
            reference = np.sqrt(-final_knn.cv_results_[f'split{fold-1}_test_score'][idx])
            plotted = curve_frame.loc[(curve_frame.k == k) & (curve_frame.fold == fold), 'cv_rmse_mpa'].iloc[0]
            assert np.isclose(reference, plotted, atol=1e-10)
    metrics = {'split_unchanged_from_baseline': True, 'development_rows': 810, 'development_mixtures': 342,
               'test_rows': 195, 'test_mixtures': 86, 'test_evaluated': False,
               'alpha_grid': ALPHAS.tolist(), 'k_grid': KS,
               'full_development_polynomial_choice': final_poly.best_params_,
               'full_development_knn_choice': final_knn.best_params_, 'summary': summary,
               'polynomial_nonconstant_features': {str(d): int(PolynomialFeatures(d, include_bias=False).fit(X).n_output_features_) for d in [1, 2, 3]},
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__}}
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps({k:v for k,v in metrics.items() if k not in ['summary','k_grid']}, indent=2))


if __name__ == '__main__':
    main()
