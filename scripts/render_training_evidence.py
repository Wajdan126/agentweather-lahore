"""Render current evaluation figures and metadata, replacing superseded report plots."""
import json
import joblib
import sys
import argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.provenance import evidence_digest
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('--report-dir',type=Path,default=Path('reports/training'))
root=parser.parse_args().report_dir
scores=pd.read_csv(root/'model_metrics.csv')
protocol=json.loads((root/'evaluation_protocol.json').read_text())
protocol['models']=sorted(scores.model.unique())
protocol['scores']=scores.to_dict('records')
(root/'training_metadata.json').write_text(json.dumps(protocol,indent=2))
forest_path=root/'evaluation_models/random_forest.joblib'
if forest_path.exists():
    model=joblib.load(forest_path)
    pd.DataFrame({'feature':protocol['feature_columns'],'importance':model.feature_importances_}).sort_values('importance',ascending=False).to_csv(root/'random_forest_feature_importance.csv',index=False)
axes=scores.pivot(index='metric',columns='model',values='rmse').plot.bar(subplots=True,figsize=(13,15),legend=False)
axes[0].figure.tight_layout(); axes[0].figure.savefig(root/'model_rmse_comparison.png',dpi=120); plt.close(axes[0].figure)
correlation=pd.read_csv(root/'historical_correlations.csv',index_col=0)
fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(correlation,vmin=-1,vmax=1,cmap='coolwarm')
ax.set_xticks(range(len(correlation)),correlation.columns,rotation=90); ax.set_yticks(range(len(correlation)),correlation.index)
fig.colorbar(im); fig.tight_layout(); fig.savefig(root/'metric_correlations.png',dpi=120); plt.close(fig)
pred=pd.read_csv(root/'validation_predictions.csv')
best=pd.read_csv(root/'best_models_by_metric.csv')
fig,axes=plt.subplots(8,1,figsize=(13,20))
for ax,row in zip(axes,best.itertuples()):
    ax.plot(pd.to_datetime(pred.forecast_for_utc),pred[f'actual_{row.metric}'],label='actual source series')
    ax.plot(pd.to_datetime(pred.forecast_for_utc),pred[f'{row.model}_{row.metric}'],label=row.model)
    ax.set_title(row.metric); ax.legend()
fig.tight_layout(); fig.savefig(root/'best_model_validation_forecasts.png',dpi=120); plt.close(fig)
history_path=root/'evaluation_models/lstm_history.json'
if history_path.exists():
    history=json.loads(history_path.read_text()); fig,ax=plt.subplots()
    ax.plot(history['loss'],label='training'); ax.plot(history['val_loss'],label='internal training-only early stopping')
    ax.legend(); ax.set_title('LSTM training history'); fig.tight_layout(); fig.savefig(root/'lstm_learning_curve.png',dpi=120); plt.close(fig)
else:
    raise FileNotFoundError('Fresh evaluation LSTM history is required to publish matching training evidence')
evidence_files=[p for p in root.iterdir() if p.is_file() and p.suffix in {'.csv','.json','.png'} and p.name!='evidence_manifest.json']
(root/'evidence_manifest.json').write_text(json.dumps({'evaluated_at_utc':protocol['evaluated_at_utc'],
    'files':{p.name:evidence_digest(p) for p in sorted(evidence_files)}},indent=2))
print('Rendered current model comparison, validation forecasts, correlations, LSTM history and metadata')
