"""Public dashboard reads the latest atomic packet published by the hourly job."""
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd
import streamlit as st

SNAPSHOT=Path(__file__).parent/'data/processed/dashboard_snapshot/dashboard_data.json'
URL='https://raw.githubusercontent.com/Wajdan126/agentweather-lahore/main/data/processed/dashboard_snapshot/dashboard_data.json'
@st.cache_data(ttl=60)
def load_packet():
    try:
        request=Request(f'{URL}?v={int(time.time()//60)}',headers={'User-Agent':'AgentWeather-Dashboard/2.0','Cache-Control':'no-cache'})
        with urlopen(request,timeout=15) as response:
            return json.load(response),'Latest published pipeline snapshot'
    except Exception as exc:
        if SNAPSHOT.exists():
            return json.loads(SNAPSHOT.read_text(encoding='utf-8')),f'Local fallback; remote refresh failed ({type(exc).__name__})'
        return {},'Snapshot unavailable'

st.set_page_config(page_title='AgentWeather Lahore',page_icon='🌦️',layout='wide')
st.title('AgentWeather — Lahore')
st.caption('Hourly weather and air-quality forecasts · Asia/Karachi · experimental project')
@st.fragment(run_every='60s')
def watch_publication():
    latest,_=load_packet()
    generation=latest.get('generated_at_utc')
    previous=st.session_state.get('published_generation')
    st.session_state['published_generation']=generation
    minute=int(time.time()//60)
    previous_minute=st.session_state.get('freshness_minute',minute)
    st.session_state['freshness_minute']=minute
    if previous is not None and (generation!=previous or minute!=previous_minute):
        st.rerun()
watch_publication()
if st.button('Refresh latest forecast'):
    load_packet.clear(); st.rerun()
packet,source=load_packet()
if not packet:
    st.error('No published forecast is available. Check the hourly workflow.'); st.stop()
forecast=pd.DataFrame(packet['forecast'])
for key in ['issued_at_utc','forecast_for_utc']:
    forecast[key]=pd.to_datetime(forecast[key],utc=True)
issued=forecast.issued_at_utc.iloc[0]
start,end=forecast.forecast_for_utc.iloc[[0,-1]]
st.info(f'Forecast window {start.tz_convert("Asia/Karachi"):%d %b %Y %H:%M}–{end.tz_convert("Asia/Karachi"):%d %b %Y %H:%M} PKT · issued {issued:%Y-%m-%d %H:%M} UTC')
st.caption(f'{source}. Pipeline published {packet["generated_at_utc"]}.')
age=(pd.Timestamp.now(tz='UTC')-issued).total_seconds()/3600
if age>3:
    st.warning(f'Forecast input is {age:.1f} hours old. The hourly pipeline may be delayed; check freshness before using it.')
for source_name in ('openweather','aqicn'):
    if packet.get('data_status',{}).get(source_name,'success')!='success':
        if source_name=='aqicn':
            st.warning('Live station AQI is temporarily unavailable. Supplemental air-quality estimates are being used.')
        else:
            st.warning(f'{source_name} collection was unavailable in this run. Check source timestamps; supplemental data may be in use.')
if packet.get('pipeline_status',{}).get('status')=='degraded':
    st.warning('The forecast was published successfully, but a later pipeline step failed. See Agent activity and the workflow run.')
station=packet.get('latest_source_observations',{}).get('aqicn')
if station:
    stamp=pd.Timestamp(station['timestamp_utc'])
    station_age=(pd.Timestamp.now(tz='UTC')-stamp).total_seconds()/3600
    st.caption(f'Latest station AQI: {station["payload"]["aqi"]:.0f} · observed {stamp.tz_convert("Asia/Karachi"):%d %b %H:%M} PKT · {station_age:.1f} hours old. Forecast values below are predictions.')
    if station_age<=6 and float(station['payload']['aqi'])>=150:
        st.warning('The latest station observation exceeds the project AQI hazard threshold. Forecast alerts describe future conditions separately.')
if packet.get('quality',{}).get('large_aqi_drop_flag'):
    st.warning('AQI quality check: the model predicts a large drop from the latest station reading. Treat the forecast cautiously and inspect data provenance.')
cols=st.columns(4)
cols[0].metric('Temperature',f'{forecast.temperature_c.min():.1f}–{forecast.temperature_c.max():.1f} °C')
cols[1].metric('Peak AQI',f'{forecast.aqi.max():.0f}')
cols[2].metric('Peak rain chance',f'{forecast.precipitation_probability_pct.max():.0f}%')
cols[3].metric('Alerts',len(packet['alerts']))
tabs=st.tabs(['Forecast','Weather report','Agent activity','EDA & validation','Explainability'])
metrics=list(packet['champions'])
with tabs[0]:
    st.subheader('Hourly forecast')
    selected=st.multiselect('Metrics',metrics,default=['temperature_c','aqi'])
    for metric in selected:
        st.caption(metric)
        st.line_chart(forecast.set_index('forecast_for_utc')[[metric]])
    st.dataframe(forecast,hide_index=True,width='stretch')
    st.download_button('Download 24-hour forecast CSV',forecast.to_csv(index=False),'lahore_forecast.csv')
    with st.expander('Data sources and collection status'):
        st.json(packet['data_status'])
        st.json(packet.get('model_bundle',{}))
        st.write('Live OpenWeather and AQICN readings take priority from their source hour and carry forward for at most six hours. Open-Meteo archived forecasts and CAMS estimates supplement remaining gaps, UV, rain probability and pollutant concentrations. These are not all station observations.')
with tabs[1]:
    st.subheader('News-style weather report')
    if packet.get('report_quality',{}).get('status')=='factual_fallback':
        st.info('A factual fallback is shown after report quality validation. The original response and correction are preserved in the audit log.')
    st.write(packet['report'])
    st.dataframe(pd.DataFrame(packet['alerts']),hide_index=True,width='stretch')
    st.download_button('Download weather report',packet['report'],'lahore_weather_report.txt')
with tabs[2]:
    st.subheader('Agent activity')
    st.dataframe(pd.DataFrame(packet['agent_calls']),hide_index=True,width='stretch')
    st.subheader('Drift events and monitoring')
    st.json(packet.get('monitoring',{}))
    checks=packet.get('drift_checks',[])
    if checks:
        st.caption('Measured drift scores and thresholds, including checks below the retraining threshold.')
        st.dataframe(pd.DataFrame(checks),hide_index=True,width='stretch')
    if packet.get('monitoring',{}).get('status')=='insufficient_history':
        st.info('Model-error monitoring is warming up: a complete 24-hour forecast must mature before it can be compared with observations. Data-drift checks still run.')
    if packet['drift_log']: st.dataframe(pd.DataFrame(packet['drift_log']),hide_index=True)
    else: st.info('No threshold crossings were logged in this run. Monitoring availability is shown above.')
    st.subheader('Failed agent calls')
    if packet['failure_log']: st.dataframe(pd.DataFrame(packet['failure_log']),hide_index=True)
    else: st.success('No failed calls in the published run.')
with tabs[3]:
    st.subheader('Historical EDA before modelling')
    st.write('Statistics, recent history, missingness, daily patterns and correlations across the source feature history.')
    eda=packet['eda']
    st.dataframe(pd.DataFrame(eda['summary']),hide_index=True)
    st.dataframe(pd.DataFrame(eda['correlation']))
    st.bar_chart(pd.Series(eda['missing_fraction'],name='Missing fraction before imputation'))
    metric=st.selectbox('Historical metric',metrics)
    history=pd.DataFrame(eda['history']); history['timestamp_utc']=pd.to_datetime(history.timestamp_utc,utc=True)
    st.line_chart(history.set_index('timestamp_utc')[[metric]])
    st.line_chart(pd.DataFrame(eda['hourly_means']).set_index('hour')[[metric]])
    st.subheader('Fresh chronological validation results')
    st.json(packet['protocol'])
    st.dataframe(pd.DataFrame(packet['model_metrics']),hide_index=True)
    st.dataframe(pd.DataFrame(packet['champions'].items(),columns=['metric','champion']),hide_index=True)
with tabs[4]:
    st.subheader('Explainability — production champion SHAP')
    metric=st.selectbox('Forecast metric for explanation',metrics,index=metrics.index('temperature_c'))
    explanation=packet['explanations'][metric]
    st.write(f'Model: {explanation["model"]}. SHAP explanation for the 24-hour-ahead prediction.')
    contributions=pd.DataFrame(explanation['contributions']).sort_values('shap_value',key=abs,ascending=False)
    st.bar_chart(contributions.head(15).set_index('feature'))
    st.dataframe(contributions,hide_index=True)
    st.caption(f'Base value {explanation["base_value"]:.3f} + all SHAP contributions = raw model output {explanation["raw_prediction"]:.3f}. Physical clipping and wind-angle wrapping are applied afterward.')
