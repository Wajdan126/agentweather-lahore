"""Reject stale or mismatched figures/metadata before publishing evaluation evidence."""
import json
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.provenance import evidence_digest


def verify(root=Path('reports/training')):
    root=Path(root)
    evidence=json.loads((root/'evidence_manifest.json').read_text())
    metadata=json.loads((root/'training_metadata.json').read_text())
    protocol=json.loads((root/'evaluation_protocol.json').read_text())
    assert evidence['evaluated_at_utc']==metadata['evaluated_at_utc']==protocol['evaluated_at_utc']
    required={'model_metrics.csv','best_models_by_metric.csv','validation_predictions.csv','sarimax_status.json',
              'model_rmse_comparison.png','metric_correlations.png','lstm_learning_curve.png',
              'best_model_validation_forecasts.png','eda_all_metrics.png','training_metadata.json'}
    assert required.issubset(evidence['files']), 'Required training evidence is missing'
    for name,digest in evidence['files'].items():
        assert evidence_digest(root/name)==digest, f'Stale or modified evidence: {name}'
    scores=pd.read_csv(root/'model_metrics.csv')
    expected=pd.DataFrame(metadata['scores'])
    pd.testing.assert_frame_equal(scores,expected,check_exact=False,rtol=1e-10)
    assert {'SARIMAX','Ridge','RandomForest','LSTM','Naive_24h'}.issubset(set(scores.model))
    assert protocol['purge_hours']==24
    print(f'Training evidence verified: {len(evidence["files"])} matching artifacts; {protocol["evaluated_at_utc"]}')


if __name__=='__main__':
    verify()
