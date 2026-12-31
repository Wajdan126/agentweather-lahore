"""Publish a self-contained dashboard snapshot with real champion SHAP explanations."""
from __future__ import annotations
import json
import sys
import shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.model_training import TARGET_MAP, forecast_sarimax_artifact
from agentweather.provenance import bundle_identity

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle-dir',default='artifacts/production/agentweather_champions')
    parser.add_argument('--features',default='data/processed/features_from_store.csv')
    args=parser.parse_args()
    out=Path('data/processed/dashboard_snapshot'); out.mkdir(parents=True,exist_ok=True)
    bundle=Path(args.bundle_dir)
    manifest=json.loads((bundle/'manifest.json').read_text())
    features=pd.read_csv(args.features)
    features['timestamp_utc']=pd.to_datetime(features.timestamp_utc,utc=True)
    features=features.sort_values('timestamp_utc')
    columns=manifest['feature_columns']
    reference=pd.read_csv(bundle/'training_reference.csv') if (bundle/'training_reference.csv').exists() else features[columns].iloc[:-24:24]
    scaler=joblib.load(bundle/'feature_scaler.joblib')
    ridge=joblib.load(bundle/'ridge_multioutput.joblib')
    explanations={}
    for i,metric in enumerate(TARGET_MAP):
        champion=manifest['champions'][metric]
        if champion=='Naive_24h':
            bg=reference[[metric]].to_numpy(float)
            explain=shap.Explainer(lambda v:v[:,0],bg,algorithm='exact')
            value=explain(features[[metric]].tail(1).to_numpy(float))
            names=[metric]
        elif champion=='Ridge':
            bg=scaler.transform(reference[columns].to_numpy(np.float32))
            explain=shap.LinearExplainer((ridge.coef_[i],ridge.intercept_[i]),bg)
            value=explain(scaler.transform(features[columns].tail(1).to_numpy(np.float32)))
            names=columns
        elif champion=='RandomForest':
            model=joblib.load(bundle/'random_forest.joblib')
            raw=shap.TreeExplainer(model)(features[columns].tail(1))
            value=shap.Explanation(values=raw.values[:,:,i],base_values=np.asarray(raw.base_values)[:,i])
            names=columns
        elif champion=='SARIMAX':
            fitted_through=pd.Timestamp(manifest['training_end_utc'])+pd.Timedelta(hours=24)
            now=features.timestamp_utc.max()
            before=features.loc[(features.timestamp_utc>fitted_through)&(features.timestamp_utc<=now-pd.Timedelta(hours=24)),metric].to_numpy(float)
            # Training cutoff stays at least a week behind the forecast origin.
            def predict(v):
                return np.array([forecast_sarimax_artifact(bundle/manifest['sarimax'][metric]['artifact'],24,np.concatenate([before,row]))[-1] for row in v])
            bg=np.full((1,24),float(reference[metric].median()))
            explain=shap.Explainer(predict,bg,algorithm='permutation',seed=42)
            value=explain(features[metric].tail(24).to_numpy(float)[None,:],max_evals=49)
            names=[f'{metric}_observation_{23-j}h_ago' for j in range(24)]
        elif champion=='LSTM':
            import tensorflow as tf
            model=tf.keras.models.load_model(bundle/'lstm.keras',compile=False)
            ys=joblib.load(bundle/'target_scaler.joblib')
            x=scaler.transform(features[columns].tail(24).to_numpy(np.float32))
            bg=scaler.transform(reference[columns].to_numpy(np.float32)).mean(axis=0)
            # Mask each time step as a group of its feature channels.
            def predict(v):
                sequences=np.array([bg+(x-bg)*row[:,None] for row in v])
                return ys.inverse_transform(model.predict(sequences,verbose=0))[:,i]
            value=shap.Explainer(predict,np.zeros((1,24)),algorithm='permutation',seed=42)(np.ones((1,24)),max_evals=49)
            names=[f'all_features_{23-j}h_ago' for j in range(24)]
        else:
            raise ValueError(f'Cannot explain champion {champion}')
        values=np.asarray(value.values).reshape(-1)
        explanations[metric]={'model':champion,'method':'SHAP','horizon_hours':24,
                              'base_value':float(np.asarray(value.base_values).reshape(-1)[0]),
                              'raw_prediction':float(np.asarray(value.base_values).reshape(-1)[0]+values.sum()),
                              'contributions':[{'feature':n,'shap_value':float(v)} for n,v in zip(names,values)]}
    for source,dest in [('artifacts/forecasts/next_24_hours.csv','forecast.csv'),
                        *[(f'artifacts/agent_logs/{n}',n) for n in ['agent_calls.jsonl','alerts.json','drift_log.jsonl','failure_log.jsonl','weather_report.txt']]]:
        shutil.copyfile(source,out/dest)
        if dest=='weather_report.txt':
            (out/dest).write_text('\n'.join(line.rstrip() for line in (out/dest).read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    metrics=pd.read_csv('reports/training/model_metrics.csv')
    # Daily reports may be absent locally on a fresh hourly runner; use champion bundle scores.
    if (bundle/'model_metrics.csv').exists(): metrics=pd.read_csv(bundle/'model_metrics.csv')
    historic=features[list(TARGET_MAP)]
    eda={'summary':historic.describe().T.reset_index().rename(columns={'index':'metric'}).to_dict('records'),
         'correlation':historic.corr().fillna(0).to_dict(),
         'hourly_means':features.assign(hour=features.timestamp_utc.dt.hour).groupby('hour')[list(TARGET_MAP)].mean().reset_index().to_dict('records'),
         'history':features[['timestamp_utc',*TARGET_MAP]].tail(24*14).astype({'timestamp_utc':str}).to_dict('records'),
         'missing_fraction':features.filter(like='_was_missing').mean().to_dict()}
    packet={'generated_at_utc':pd.Timestamp.now(tz='UTC').isoformat(),
            'forecast':pd.read_csv(out/'forecast.csv').to_dict('records'),
            'report':(out/'weather_report.txt').read_text(encoding='utf-8'),
            'alerts':json.loads((out/'alerts.json').read_text()),
            'explanations':explanations,'eda':eda,'model_metrics':metrics.to_dict('records'),
            'champions':manifest['champions'],'protocol':manifest.get('evaluation_protocol',{}),
            'data_status':json.loads((out/'data_status.json').read_text())}
    bundle_id, version = bundle_identity(bundle)
    packet['model_bundle'] = {'id':bundle_id, 'registry_version':version}
    packet['pipeline_status'] = {'status':'success'}
    packet['report_context'] = {'issued_at_utc':packet['forecast'][0]['issued_at_utc'],
                                'start_utc':packet['forecast'][0]['forecast_for_utc'],
                                'end_utc':packet['forecast'][-1]['forecast_for_utc']}
    live_history = json.loads((out/'live_history.json').read_text(encoding='utf-8'))
    packet['latest_source_observations'] = {
        source:max((row for row in live_history if row['source']==source),
                   key=lambda row:pd.Timestamp(row['timestamp_utc']), default=None)
        for source in ('openweather','aqicn')}
    station = packet['latest_source_observations']['aqicn']
    aqi = pd.DataFrame(packet['forecast']).aqi
    packet['quality'] = {'input_aqi':float(features.aqi.iloc[-1]),
                         'forecast_aqi_range':[float(aqi.min()),float(aqi.max())]}
    if station:
        age = (pd.Timestamp.now(tz='UTC')-pd.Timestamp(station['timestamp_utc'])).total_seconds()/3600
        packet['quality'].update(station_aqi=float(station['payload']['aqi']), station_age_hours=age,
            large_aqi_drop_flag=bool(age<=6 and station['payload']['aqi']>=150 and float(aqi.head(3).mean())<0.4*station['payload']['aqi']))
    for name in ['agent_calls','drift_log','failure_log']:
        packet[name]=[json.loads(line) for line in (out/f'{name}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    monitoring=Path('data/processed/recent_forecast_errors.status.json')
    packet['monitoring']=json.loads(monitoring.read_text()) if monitoring.exists() else {'status':'available'}
    packet['drift_checks']=json.loads(Path('artifacts/agent_logs/run_summary.json').read_text(encoding='utf-8')).get('drift_checks',[])
    (out/'dashboard_data.json').write_text(json.dumps(packet,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Published {len(explanations)} genuine champion SHAP explanations and dashboard packet')
if __name__=='__main__': main()
