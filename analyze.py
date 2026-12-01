"""Analysis Complete checkpoint: development diagnostics, protocol freeze, one test pass.

python analyze.py development
python analyze.py freeze
python analyze.py test

Existing test predictions are reused; a started test pass cannot silently be rerun.
"""
from pathlib import Path
import argparse
import hashlib
import json
import importlib.metadata
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results'
BOOT_REPS = 5000
DEV_BOOT_SEED, TEST_BOOT_SEED = 5420001, 5420002
NEAR_THRESHOLDS = [1e-12, .001, .01, .05, .1]
NEAR_PRIMARY = .01
COARSE_KG_M3 = 1.0
PENALTIES = np.logspace(-8, 8, 17)
MODELS = ['Mean', 'OLS', 'Polynomial', 'kNN']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding='utf-8')


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(pred))**2)))


def estimators():
    return {'Mean': DummyRegressor(strategy='mean'),
            'OLS': Pipeline([('scale', StandardScaler()), ('linear', LinearRegression())]),
            'Polynomial': Pipeline([('poly', PolynomialFeatures(degree=3, include_bias=False)),
                                    ('scale', StandardScaler()), ('ridge', Ridge(alpha=1.0))]),
            'kNN': Pipeline([('scale', StandardScaler()),
                             ('knn', KNeighborsRegressor(n_neighbors=2, weights='uniform', algorithm='brute', n_jobs=1))])}


def load():
    path = BASE / 'data' / 'Concrete_Data.xls'
    assert digest(path) == '710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4'
    raw = pd.read_excel(path, engine='xlrd')
    raw.index += 1
    manifest = pd.read_csv(BASE / 'data' / 'split_manifest.csv')
    assert len(manifest) == 1005
    assert manifest.groupby('mixture_id')['split'].nunique().max() == 1
    assert manifest.groupby('mixture_id')['cv_fold'].nunique().max() == 1
    dev = manifest.loc[manifest.split == 'development'].reset_index(drop=True)
    test = manifest.loc[manifest.split == 'test'].reset_index(drop=True)
    assert (len(dev), len(test), dev.mixture_id.nunique(), test.mixture_id.nunique()) == (810,195,342,86)
    # Development diagnostics do not extract test inputs or targets.
    rows = raw.loc[dev.source_row]
    X, y = rows.iloc[:, :8].to_numpy(float), rows.iloc[:, 8].to_numpy(float)
    g = dev.mixture_id.to_numpy()
    folds = [(np.flatnonzero(dev.cv_fold.to_numpy() != f), np.flatnonzero(dev.cv_fold.to_numpy() == f)) for f in range(1,6)]
    return raw, manifest, dev, test, X, y, g, folds


def saved_oof(dev, y):
    old = pd.read_csv(BASE / 'data' / 'baseline_oof_predictions.csv')
    new = pd.read_csv(BASE / 'data' / 'draft_oof_predictions.csv')
    wide = dev[['source_row','mixture_id','cv_fold']].copy().rename(columns={'cv_fold':'fold'})
    wide['actual_mpa'] = y
    for name, data, label in [('Mean',old,'Training mean'), ('OLS',old,'Linear regression'),
                              ('Polynomial',new,'Polynomial family (nested)'), ('kNN',new,'kNN family (nested)')]:
        data = data.loc[data.model == label].set_index('source_row')
        assert len(data) == len(wide) and data.index.is_unique
        assert np.allclose(data.loc[wide.source_row,'actual_mpa'], y)
        assert (data.loc[wide.source_row,'fold'].to_numpy() == wide.fold).all()
        wide[name] = data.loc[wide.source_row,'predicted_mpa'].to_numpy()
    return wide


def bootstrap(wide, seed, split):
    groups, inverse = np.unique(wide.mixture_id.to_numpy(), return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    error = np.column_stack([(wide.actual_mpa.to_numpy()-wide[m].to_numpy())**2 for m in MODELS])
    sums = np.column_stack([np.bincount(inverse, weights=error[:,j]) for j in range(len(MODELS))])
    draws = np.random.default_rng(seed).integers(0,len(groups),size=(BOOT_REPS,len(groups)))
    boot_scores = np.sqrt(sums[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None])
    observed = np.sqrt(error.mean(axis=0))
    records=[]
    for j,name in enumerate(MODELS):
        delta = boot_scores[:,j]-boot_scores[:,1]
        records.append({'split':split,'model':name,'n_rows':len(wide),'n_mixtures':len(groups),
                        'rmse_mpa':float(observed[j]), 'rmse_ci_low':float(np.quantile(boot_scores[:,j],.025)),
                        'rmse_ci_high':float(np.quantile(boot_scores[:,j],.975)),
                        'delta_vs_ols_mpa':float(observed[j]-observed[1]),
                        'delta_ci_low':float(np.quantile(delta,.025)), 'delta_ci_high':float(np.quantile(delta,.975))})
    np.savez_compressed(OUT/f'{split}_bootstrap_draws.npz',groups=groups,draws=draws,rmse=boot_scores)
    return pd.DataFrame(records)


def development():
    if (BASE/'protocol.json').exists():
        raise RuntimeError('Protocol is already frozen; development artifacts must not be regenerated.')
    OUT.mkdir(parents=True,exist_ok=True)
    raw, manifest, dev, test, X, y, g, folds = load()
    wide = saved_oof(dev,y)
    wide.to_csv(OUT/'development_predictions.csv',index=False)
    bs = bootstrap(wide, DEV_BOOT_SEED, 'development')
    bs.to_csv(OUT/'development_bootstrap.csv',index=False)
    neighbors, penalty = [], []
    with threadpool_limits(limits=1):
        for fold,(train,valid) in enumerate(folds,start=1):
            assert set(g[train]).isdisjoint(set(g[valid]))
            scaler = StandardScaler().fit(X[train,:7])
            distances=cdist(scaler.transform(X[valid,:7]),scaler.transform(X[train,:7]),metric='euclidean')
            nearest=distances.argmin(axis=1)
            raw_distances=cdist(X[valid,:7],X[train,:7],metric='chebyshev')
            for pos,row in enumerate(valid):
                nearrow=train[nearest[pos]]
                neighbors.append({'source_row':int(dev.source_row.iloc[row]),'mixture_id':int(g[row]),'fold':fold,
                                  'distance7':float(distances[pos,nearest[pos]]),
                                  'nearest_train_source_row':int(dev.source_row.iloc[nearrow]),
                                  'nearest_train_mixture':int(g[nearrow]),
                                  'nearest_age_gap_days':float(abs(X[row,7]-X[nearrow,7])),
                                  'raw_min_maxdiff_kg_m3':float(raw_distances[pos].min())})
            for alpha in PENALTIES:
                fitted=Pipeline([('poly',PolynomialFeatures(degree=3,include_bias=False)),
                                 ('scale',StandardScaler()),('ridge',Ridge(alpha=float(alpha)))]).fit(X[train],y[train])
                penalty.append({'fold':fold,'alpha':float(alpha),'train_rmse_mpa':rmse(y[train],fitted.predict(X[train])),
                                'cv_rmse_mpa':rmse(y[valid],fitted.predict(X[valid]))})
        nn=pd.DataFrame(neighbors)
        nn.to_csv(OUT/'near_neighbor_rows.csv',index=False)
        pd.DataFrame(penalty).to_csv(OUT/'degree3_penalty_curve.csv',index=False)
        counts=[]
        for threshold in NEAR_THRESHOLDS:
            part=nn.loc[nn.distance7<=threshold]
            counts.append({'threshold':threshold,'n_rows':len(part),'n_mixtures':int(part.mixture_id.nunique()),'row_fraction':len(part)/len(nn)})
        pd.DataFrame(counts).to_csv(OUT/'near_neighbor_counts.csv',index=False)
        joined=wide.merge(nn[['source_row','distance7']],on='source_row',validate='one_to_one')
        subgroup=[]
        for label,mask in [('near',joined.distance7<=NEAR_PRIMARY),('far',joined.distance7>NEAR_PRIMARY)]:
            part=joined.loc[mask]
            for model in MODELS:
                subgroup.append({'subgroup':label,'model':model,'n_rows':len(part),'n_mixtures':int(part.mixture_id.nunique()),
                                 'rmse_mpa':rmse(part.actual_mpa,part[model]) if len(part) else None})
        pd.DataFrame(subgroup).to_csv(OUT/'near_neighbor_subgroups.csv',index=False)

        # Outcome-blind development-only sensitivity: join recipe IDs whose raw
        # ingredient differences are <=1 kg/m^3 in every one of the seven inputs.
        # Connected components handle transitive links. No test split is changed.
        unique=dev.assign(**{f'x{j}':X[:,j] for j in range(7)}).drop_duplicates('mixture_id')
        recipe=unique[[f'x{j}' for j in range(7)]].to_numpy()
        adjacency=cdist(recipe,recipe,metric='chebyshev')<=COARSE_KG_M3+1e-10
        n_components,labels=connected_components(csr_matrix(adjacency),directed=False)
        lookup=dict(zip(unique.mixture_id,labels))
        coarse=np.array([lookup[i] for i in g])
        comp_manifest=dev[['source_row','mixture_id']].copy();comp_manifest['component_id']=coarse
        comp_manifest['sensitivity_fold']=0
        sensitivity=[]
        for fold,(train,valid) in enumerate(GroupKFold(5).split(X,y,coarse),start=1):
            assert set(coarse[train]).isdisjoint(set(coarse[valid]))
            assert cdist(X[valid,:7],X[train,:7],metric='chebyshev').min()>COARSE_KG_M3-1e-10
            comp_manifest.loc[valid,'sensitivity_fold']=fold
            for name,model in estimators().items():
                fitted=clone(model).fit(X[train],y[train]);pred=fitted.predict(X[valid])
                sensitivity.extend({'model':name,'fold':fold,'source_row':int(dev.source_row.iloc[row]),
                                    'mixture_id':int(g[row]),'component_id':int(coarse[row]),
                                    'actual_mpa':float(y[row]),'predicted_mpa':float(p)} for row,p in zip(valid,pred))
        sp=pd.DataFrame(sensitivity);sp.to_csv(OUT/'coarse_group_predictions.csv',index=False)
        comp_manifest.to_csv(OUT/'coarse_group_manifest.csv',index=False)
        sensitivity_summary=[]
        for name,part in sp.groupby('model'):
            vals=[rmse(f.actual_mpa,f.predicted_mpa) for _,f in part.groupby('fold')]
            sensitivity_summary.append({'model':name,'mean_cv_rmse_mpa':float(np.mean(vals)),
                                        'fold_sd_mpa':float(np.std(vals,ddof=1)),
                                        'pooled_oof_rmse_mpa':rmse(part.actual_mpa,part.predicted_mpa)})
        pd.DataFrame(sensitivity_summary).to_csv(OUT/'coarse_group_summary.csv',index=False)
        coarse_wide=comp_manifest[['source_row','component_id']].rename(columns={'component_id':'mixture_id'}).copy()
        coarse_wide['actual_mpa']=y
        for name in MODELS:
            values=sp.loc[sp.model==name].set_index('source_row')
            coarse_wide[name]=values.loc[coarse_wide.source_row,'predicted_mpa'].to_numpy()
        bootstrap(coarse_wide,DEV_BOOT_SEED+100,'sensitivity').to_csv(OUT/'coarse_group_bootstrap.csv',index=False)
    analysis={'test_evaluated':False,'diagnostics_use_development_only':True,
              'near_primary_distance7_threshold':NEAR_PRIMARY,'near_counts':counts,
              'raw_near_rows_at_0.1':int((nn.raw_min_maxdiff_kg_m3<=.1+1e-10).sum()),
              'raw_near_rows_at_1.0':int((nn.raw_min_maxdiff_kg_m3<=1.0+1e-10).sum()),
              'distance7_quantiles':{str(q):float(nn.distance7.quantile(q)) for q in [0,.1,.25,.5,.75,.9,1]},
              'original_dev_mixtures':342,'coarse_components':int(n_components),
              'coarse_merged_recipe_count':int(342-n_components),
              'coarse_threshold_kg_m3':COARSE_KG_M3,
              'penalty_grid':PENALTIES.tolist(),'bootstrap_replicates':BOOT_REPS,'bootstrap_seed':DEV_BOOT_SEED}
    save_json(OUT/'development_analysis.json',analysis)
    print(bs.to_string(index=False))
    print(json.dumps(analysis,indent=2))
    print(pd.DataFrame(subgroup).to_string(index=False))
    print(pd.DataFrame(sensitivity_summary).to_string(index=False))


def freeze():
    protocol=BASE/'protocol.json'
    if protocol.exists():
        print('Protocol already exists; keeping it unchanged.');return
    assert (OUT/'development_analysis.json').exists()
    inputs=[BASE/'data/Concrete_Data.xls',BASE/'data/split_manifest.csv',
            BASE/'data/baseline_oof_predictions.csv',BASE/'data/draft_oof_predictions.csv',
            OUT/'development_predictions.csv',OUT/'development_analysis.json',BASE/'analyze.py']
    payload={'analysis_date':'2026-11-30','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
             'test_previously_evaluated':False,'test_rows':195,'test_mixtures':86,
             'model_specification':{'Mean':'training mean','OLS':'eight raw predictors, intercept, fold/development standardization',
                'Polynomial':{'degree':3,'alpha':1.0,'features':164,'standardize':'after expansion, fit on development only'},
                'kNN':{'k':2,'distance':'Euclidean on development-standardized eight inputs','weights':'uniform','algorithm':'brute'}},
             'selection_source':'November 16 full-development grouped CV, unchanged after diagnostics',
             'diagnostics_only':{'degree3_penalty_grid':PENALTIES.tolist(),'near_threshold':NEAR_PRIMARY,
                                 'coarse_group_threshold_kg_m3':COARSE_KG_M3,'sensitivity_models':'same fixed primary specifications'},
             'test_scoring_rule':'one prediction pass; subsequent runs reuse saved predictions, no retuning',
             'metric':'row-weighted RMSE in MPa','bootstrap_unit':'exact mixture ID; all ages, with multiplicity',
             'bootstrap_replicates':BOOT_REPS,'dev_bootstrap_seed':DEV_BOOT_SEED,'test_bootstrap_seed':TEST_BOOT_SEED,
             'interval':'2.5th and 97.5th percentiles; same group draws for all models',
             'difference':'model RMSE minus OLS RMSE; negative is improvement',
             'versions':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn']},
             'sha256':{str(p.relative_to(BASE)):digest(p) for p in inputs}}
    with protocol.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2)
    print('Protocol frozen before the first test pass:',payload['frozen_at_utc'])


def test_once():
    p=BASE/'protocol.json';assert p.exists(),'Freeze the protocol first.'
    protocol=json.loads(p.read_text())
    for relative,expected in protocol['sha256'].items():
        assert digest(BASE/relative)==expected,f'Frozen input changed: {relative}'
    output=OUT/'test_predictions.csv';started=BASE/'test_evaluation_started.json'
    if output.exists():
        assert started.exists()
        previous=json.loads((BASE/'test_evaluation_completed.json').read_text())
        assert digest(output)==previous['test_predictions_sha256']
        print('Reusing the frozen test predictions; no new fits or test predictions.')
        return
    assert not started.exists(),'A test pass previously started without completing; inspect it before any recovery.'
    raw,manifest,dev,test,X,y,g,folds=load()
    fitted={}
    with threadpool_limits(limits=1):
        for name,model in estimators().items():fitted[name]=model.fit(X,y)
        with started.open('x',encoding='utf-8') as f:
            json.dump({'started_at_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':digest(p)},f,indent=2)
        rows=raw.loc[test.source_row]
        X_test=rows.iloc[:,:8].to_numpy(float);y_test=rows.iloc[:,8].to_numpy(float)
        wide=test[['source_row','mixture_id']].copy();wide['actual_mpa']=y_test
        for name in MODELS:wide[name]=fitted[name].predict(X_test)
    wide.to_csv(output,index=False)
    bs=bootstrap(wide,TEST_BOOT_SEED,'test')
    bs.to_csv(OUT/'test_bootstrap.csv',index=False)
    save_json(BASE/'test_evaluation_completed.json',{'completed_at_utc':datetime.now(timezone.utc).isoformat(),
              'protocol_sha256':digest(p),'test_predictions_sha256':digest(output),
              'n_test_rows':len(wide),'n_test_mixtures':int(wide.mixture_id.nunique()),
              'model_settings_changed_after_test':False})
    print(bs.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['development','freeze','test'])
    args=parser.parse_args()
    {'development':development,'freeze':freeze,'test':test_once}[args.stage]()
