"""Independent saved-artifact audit. Does not fit models or predict on test."""
from pathlib import Path, PureWindowsPath
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
protocol=json.loads((BASE/'protocol.json').read_text())
started=json.loads((BASE/'test_evaluation_started.json').read_text())
completed=json.loads((BASE/'test_evaluation_completed.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for path,value in protocol['sha256'].items():
    relative=PureWindowsPath(path)
    assert not relative.is_absolute() and not relative.drive and '..' not in relative.parts
    assert sha(BASE.joinpath(*relative.parts))==value,path
for path,value in json.loads((BASE/'PRESERVED_ARTIFACTS_SHA256.json').read_text()).items():
    assert sha(BASE.joinpath(*PureWindowsPath(path).parts))==value,path
assert started['protocol_sha256']==sha(BASE/'protocol.json')==completed['protocol_sha256']
assert datetime.fromisoformat(protocol['frozen_at_utc'])<datetime.fromisoformat(started['started_at_utc'])<datetime.fromisoformat(completed['completed_at_utc'])
assert sha(BASE/'results/test_predictions.csv')==completed['test_predictions_sha256']
manifest=pd.read_csv(BASE/'data/split_manifest.csv')
assert manifest.groupby('mixture_id')['split'].nunique().max()==1
assert manifest.groupby('mixture_id')['cv_fold'].nunique().max()==1
for name in ['development','test']:
    frame=pd.read_csv(BASE/f'results/{name}_predictions.csv')
    expected=manifest.loc[manifest.split==name]
    assert set(frame.source_row)==set(expected.source_row)
    assert not frame.source_row.duplicated().any()
    draws=np.load(BASE/f'results/{name}_bootstrap_draws.npz')
    table=pd.read_csv(BASE/f'results/{name}_bootstrap.csv').set_index('model')
    for j,m in enumerate(['Mean','OLS','Polynomial','kNN']):
        actual=np.sqrt(np.mean((frame.actual_mpa-frame[m])**2))
        assert np.isclose(actual,table.loc[m,'rmse_mpa'])
        assert np.allclose(np.quantile(draws['rmse'][:,j]-draws['rmse'][:,1],[.025,.975]),table.loc[m,['delta_ci_low','delta_ci_high']].to_numpy(float))
    # A literal resampling of all rows per sampled ID independently checks the
    # aggregate-based bootstrap, including group and row multiplicities.
    for index in [0,17,4999]:
        sampled=pd.concat([frame.loc[frame.mixture_id==draws['groups'][int(i)]] for i in draws['draws'][index]],ignore_index=True)
        values=[np.sqrt(np.mean((sampled.actual_mpa-sampled[m])**2)) for m in ['Mean','OLS','Polynomial','kNN']]
        assert np.allclose(values,draws['rmse'][index])
    print(name,': saved RMSE, paired intervals, and whole-recipe replication checked')
nn=pd.read_csv(BASE/'results/near_neighbor_rows.csv')
assert (nn.mixture_id!=nn.nearest_train_mixture).all()
training=manifest.set_index('source_row')
assert (training.loc[nn.nearest_train_source_row,'cv_fold'].to_numpy()!=nn.fold.to_numpy()).all()
assert set(training.loc[nn.nearest_train_source_row,'split'])=={'development'}
assert nn.source_row.nunique()==810
assert (nn.distance7<=.01).sum()==8
coarse=pd.read_csv(BASE/'results/coarse_group_manifest.csv')
assert coarse.groupby('component_id').sensitivity_fold.nunique().max()==1
assert coarse.component_id.nunique()==268
print('Freeze chronology, checksums, mixture separation, and neighbor/component audits checked.')

# Check every saved resample, including the component sensitivity experiment.
# These checks only read existing predictions and never refit or retune models.
for name,seed in [('development',5420001),('test',5420002),('sensitivity',5420101)]:
    if name=='sensitivity':
        long=pd.read_csv(BASE/'results/coarse_group_predictions.csv')
        frame=long.pivot(index=['source_row','component_id','actual_mpa'],columns='model',values='predicted_mpa').reset_index().rename(columns={'component_id':'mixture_id'})
        table=pd.read_csv(BASE/'results/coarse_group_bootstrap.csv').set_index('model')
    else:
        frame=pd.read_csv(BASE/f'results/{name}_predictions.csv')
        table=pd.read_csv(BASE/f'results/{name}_bootstrap.csv').set_index('model')
        expected=manifest.loc[manifest.split==name].set_index('source_row')
        assert np.array_equal(frame.mixture_id,expected.loc[frame.source_row,'mixture_id'])
    models=['Mean','OLS','Polynomial','kNN']
    saved=np.load(BASE/f'results/{name}_bootstrap_draws.npz')
    groups,inverse=np.unique(frame.mixture_id,return_inverse=True)
    assert np.array_equal(groups,saved['groups'])
    draws=np.random.default_rng(seed).integers(0,len(groups),size=(5000,len(groups)))
    assert np.array_equal(draws,saved['draws'])
    errors=(frame[models].to_numpy()-frame.actual_mpa.to_numpy()[:,None])**2
    counts=np.bincount(inverse)
    sums=np.column_stack([np.bincount(inverse,weights=errors[:,j]) for j in range(4)])
    scores=np.sqrt(sums[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None])
    assert np.allclose(scores,saved['rmse'])
    observed=np.sqrt(errors.mean(axis=0))
    for j,model in enumerate(models):
        assert np.isclose(observed[j],table.loc[model,'rmse_mpa'])
        assert np.isclose(observed[j]-observed[1],table.loc[model,'delta_vs_ols_mpa'])
        assert np.allclose(np.quantile(scores[:,j],[.025,.975]),table.loc[model,['rmse_ci_low','rmse_ci_high']].to_numpy(float))
        assert np.allclose(np.quantile(scores[:,j]-scores[:,1],[.025,.975]),table.loc[model,['delta_ci_low','delta_ci_high']].to_numpy(float))
    print(name,': all 5000 paired bootstrap draws and percentile intervals checked')
print('All saved-artifact checks passed; no model was refitted or retuned.')
