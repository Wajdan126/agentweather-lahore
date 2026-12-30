"""Purged chronological evaluation with identical 24-hour windows for all families."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

METRICS = ['aqi','temperature_c','precipitation_mm','precipitation_probability_pct','humidity_pct','uv_index','wind_speed_mps','wind_direction_deg']

def residuals(actual, predicted, metric):
    diff = np.asarray(predicted)-np.asarray(actual)
    return (diff+180)%360-180 if metric == 'wind_direction_deg' else diff

def score(actual, predicted, metric):
    diff = residuals(actual, predicted, metric)
    center = np.rad2deg(np.arctan2(np.sin(np.deg2rad(actual)).mean(), np.cos(np.deg2rad(actual)).mean()))%360 if metric=='wind_direction_deg' else np.mean(actual)
    denom = np.sum(residuals(actual, center, metric)**2)
    return {'rmse':float(np.sqrt(np.mean(diff**2))), 'mae':float(np.mean(abs(diff))), 'r2':float(1-np.sum(diff**2)/denom) if denom>0 else 0.0}

def sequence(values, positions):
    return np.array([values[p-23:p+1] for p in positions], dtype=np.float32)

def fit_families(frame, features, destination, include_lstm=True):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    x = frame[features].to_numpy(dtype=np.float32)
    y = frame[[f'target_{m}_t_plus_24h' for m in METRICS]].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    ridge = Ridge(alpha=10).fit(xs,y)
    forest = RandomForestRegressor(n_estimators=100,max_depth=12,min_samples_leaf=3,n_jobs=2,random_state=42).fit(x,y)
    joblib.dump(scaler,destination/'feature_scaler.joblib')
    joblib.dump(ridge,destination/'ridge_multioutput.joblib')
    joblib.dump(forest,destination/'random_forest.joblib')
    models = {'Ridge':ridge,'RandomForest':forest,'scaler':scaler}
    if include_lstm:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        try:
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass
        ys = StandardScaler().fit(y)
        positions = np.arange(23,len(x))
        model = tf.keras.Sequential([tf.keras.layers.Input((24,len(features))),tf.keras.layers.LSTM(24),tf.keras.layers.Dense(8)])
        model.compile(optimizer='adam',loss='mse')
        # Training-only chronological early stopping; outer validation remains untouched.
        xx = sequence(xs,positions)
        yy = ys.transform(y)[positions]
        cut = int(len(xx)*.9)
        hist = model.fit(xx[:cut], yy[:cut], validation_data=(xx[cut:],yy[cut:]),epochs=12,batch_size=64,shuffle=False,verbose=0,
                         callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
        model.save(destination/'lstm.keras')
        joblib.dump(ys,destination/'target_scaler.joblib')
        (destination/'lstm_history.json').write_text(json.dumps(hist.history))
        models.update({'LSTM':model,'target_scaler':ys})
    return models

def direct_predictions(models, history, features, positions):
    x = history[features].to_numpy(dtype=np.float32)
    xs = models['scaler'].transform(x)
    predictions = {'Ridge':models['Ridge'].predict(xs[positions]),'RandomForest':models['RandomForest'].predict(x[positions]),
                   'Naive_24h':history.iloc[positions][METRICS].to_numpy(dtype=float)}
    if 'LSTM' in models:
        predictions['LSTM'] = models['target_scaler'].inverse_transform(models['LSTM'].predict(sequence(xs,positions),verbose=0))
    return predictions

def evaluate(frame, features, report_dir, include_lstm=True):
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True,exist_ok=True)
    # Historical EDA is produced before fitting any model.
    frame[METRICS].describe().T.to_csv(report_dir/'historical_eda_summary.csv')
    frame[METRICS].corr().to_csv(report_dir/'historical_correlations.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    axes=frame[METRICS].plot(subplots=True,figsize=(12,18),title='Lahore source history before modelling')
    axes[0].figure.tight_layout()
    axes[0].figure.savefig(report_dir/'eda_all_metrics.png',dpi=120)
    plt.close(axes[0].figure)
    val_count = min(168, (len(frame)//5)//24*24)
    if val_count<48:
        raise ValueError('Need at least 240 hourly rows for chronological evaluation')
    split = len(frame)-val_count
    train = frame.iloc[:split-24].copy()
    positions = np.arange(split,len(frame))
    models = fit_families(train,features,report_dir/'evaluation_models',include_lstm)
    predictions = direct_predictions(models,frame,features,positions)
    sarimax = np.zeros((val_count,8))
    stamps = pd.to_datetime(frame.timestamp_utc,utc=True)
    cutoff = pd.Timestamp(train.timestamp_utc.iloc[-1])+pd.Timedelta(hours=24)
    from .model_training import fit_sarimax
    statistical_status = {}
    for j,metric in enumerate(METRICS):
        fitted = fit_sarimax(train[f'target_{metric}_t_plus_24h'].to_numpy())
        statistical_status[metric] = {'converged':bool(fitted.mle_retvals.get('converged', False)),
                                     'order':list(fitted.model.order), 'seasonal_order':list(fitted.model.seasonal_order),
                                     'min_ar_root':float(min(abs(fitted.arroots)))}
        for block in range(0,val_count,24):
            origin = stamps.iloc[split+block+23]
            new = frame.loc[(stamps>cutoff)&(stamps<=origin),metric].to_numpy()
            if len(new):
                fitted = fitted.append(new,refit=False)
            sarimax[block:block+24,j] = np.asarray(fitted.forecast(24))
            cutoff = origin
        cutoff = pd.Timestamp(train.timestamp_utc.iloc[-1])+pd.Timedelta(hours=24)
    predictions['SARIMAX'] = sarimax
    rows=[]
    for name,pred in predictions.items():
        pred[:,[0,2,5,6]]=np.maximum(pred[:,[0,2,5,6]],0)
        pred[:,[3,4]]=np.clip(pred[:,[3,4]],0,100)
        pred[:,7]%=360
        for j,metric in enumerate(METRICS):
            eligible = name != 'SARIMAX' or statistical_status[metric]['converged']
            rows.append({'model':name,'metric':metric,'eligible':eligible,**score(frame.iloc[positions][f'target_{metric}_t_plus_24h'].to_numpy(),pred[:,j],metric)})
    scores = pd.DataFrame(rows)
    eligible_scores = scores.loc[scores.eligible]
    best = scores.loc[eligible_scores.groupby('metric').rmse.idxmin()].reset_index(drop=True)
    scores.to_csv(report_dir/'model_metrics.csv',index=False)
    (report_dir/'sarimax_status.json').write_text(json.dumps(statistical_status,indent=2))
    best.to_csv(report_dir/'best_models_by_metric.csv',index=False)
    metadata={'protocol':'purged chronological; 24-hour blocks, shared issue times; circular wind-direction errors',
              'feature_columns':features,
              'training_rows':len(train),'validation_rows':val_count,'purge_hours':24,
              'training_label_end_utc':(pd.Timestamp(train.timestamp_utc.iloc[-1])+pd.Timedelta(hours=24)).isoformat(),
              'first_validation_feature_utc':pd.Timestamp(frame.timestamp_utc.iloc[split]).isoformat(),
              'evaluated_at_utc':pd.Timestamp.now(tz='UTC').isoformat()}
    (report_dir/'evaluation_protocol.json').write_text(json.dumps(metadata,indent=2))
    evidence = pd.DataFrame({'feature_timestamp_utc':stamps.iloc[positions].to_numpy(),'forecast_for_utc':(stamps.iloc[positions]+pd.Timedelta(hours=24)).to_numpy()})
    for j,m in enumerate(METRICS):
        evidence[f'actual_{m}']=frame.iloc[positions][f'target_{m}_t_plus_24h'].to_numpy()
        for name,pred in predictions.items():
            evidence[f'{name}_{m}']=pred[:,j]
    evidence.to_csv(report_dir/'validation_predictions.csv',index=False)
    return best, metadata
