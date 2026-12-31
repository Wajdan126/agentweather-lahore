"""Four-agent reasoning workflow for AgentWeather.

The workflow is deliberately deterministic by default.  It can run in a local
checkout and in CI without an LLM, while the report node uses Groq when
configured and retains deterministic fallbacks. If LangGraph is installed, the
same four functions are wired as graph nodes.  Otherwise a dependency-free
sequential runner preserves the exact node order and state contract.
"""

from __future__ import annotations

import json
import re
import hashlib
import os
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, TypedDict

import numpy as np
import pandas as pd

METRICS = (
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_deg",
)


class AgentState(TypedDict, total=False):
    forecast: pd.DataFrame
    training_features: pd.DataFrame
    live_features: pd.DataFrame
    validation_metrics: Mapping[str, float]
    ledger: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    report: str
    drift_events: list[dict[str, Any]]
    retrain_requested: bool
    agent_calls: list[dict[str, Any]]
    failure_log: list[dict[str, Any]]
    _llm_call: dict[str, Any]
    recent_errors: Mapping[str, float]
    previous_state: dict[str, Any]
    forecast_builder: Callable
    report_date: str
    drift_checks: list[dict[str, Any]]
    audit_dir: str
    run_id: str
    report_signature: str
    monitoring_details: dict[str, Any]


@dataclass(frozen=True)
class AgentRunSummary:
    forecast_rows: int
    alert_count: int
    drift_count: int
    retrain_requested: bool
    report: str
    output_dir: Path


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str, sort_keys=True) + "\n")


def _call(node: str, state: AgentState, fn: Callable[[AgentState], dict[str, Any]]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        update = fn(state)
        status = "success"
        error = None
    except Exception as exc:
        update = {}
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
    call = {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "agent": node,
        "status": status,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "prompt": f"Run {node} on the current AgentWeather state",
        "response": json.dumps({k:v for k,v in update.items() if k not in {'forecast','forecast_builder','_llm_call','ledger'}},default=str) if status == "success" else None,
        "error": error,
    }
    llm_call = update.get("_llm_call")
    if isinstance(llm_call, dict):
        # Keep the normal agent-call row, while recording the provider-specific
        # prompt/response/status required for auditing LLM calls.
        call.update(
            {
                "provider": llm_call.get("provider", "groq"),
                "model": llm_call.get("model"),
                "llm_status": llm_call.get("status"),
                "llm_latency_ms": llm_call.get("latency_ms"),
                "prompt": llm_call.get("prompt", call["prompt"]),
                "response": llm_call.get("response"),
                "error": llm_call.get("error"),
            }
        )
        if llm_call.get("status") == "failed":
            call["status"] = "failed"
            state.setdefault("failure_log", []).append(
                {
                    "timestamp_utc": call["timestamp_utc"],
                    "agent": node,
                    "provider": llm_call.get("provider", "groq"),
                    "model": llm_call.get("model"),
                    "status": "failed",
                    "latency_ms": llm_call.get("latency_ms"),
                    "prompt": llm_call.get("prompt"),
                    "error": llm_call.get("error"),
                }
            )
    state.setdefault("agent_calls", []).append(call)
    audit = Path(state['audit_dir']) if state.get('audit_dir') else None
    if error:
        state.setdefault('failure_log', []).append(dict(call))
    if audit:
        # Persist at each node boundary, including failures that abort the graph.
        _append_jsonl(audit/'agent_calls.jsonl', [call])
        if error or (isinstance(llm_call, dict) and llm_call.get('status') == 'failed'):
            _append_jsonl(audit/'failure_log.jsonl', [state['failure_log'][-1]])
        _append_jsonl(audit/'drift_log.jsonl', update.get('drift_events', []))
    if error:
        if audit and state.get('ledger'):
            _append_jsonl(audit/'forecast_ledger.jsonl', state['ledger'])
        raise RuntimeError(error) from None
    update['agent_calls'] = state['agent_calls']
    update['failure_log'] = state.get('failure_log', [])
    return update


def forecast_agent(state: AgentState) -> dict[str, Any]:
    forecast = state['forecast_builder']() if state.get('forecast_builder') else state["forecast"].copy()
    required = {"issued_at_utc", "forecast_for_utc", *METRICS}
    missing = sorted(required - set(forecast.columns))
    if missing:
        raise ValueError(f"Forecast is missing columns: {missing}")
    forecast["issued_at_utc"] = pd.to_datetime(forecast["issued_at_utc"], utc=True)
    forecast["forecast_for_utc"] = pd.to_datetime(forecast["forecast_for_utc"], utc=True)
    if forecast.empty or forecast["forecast_for_utc"].duplicated().any():
        raise ValueError("Forecast must contain unique hourly rows")
    ledger = [
        {
            "timestamp_utc": row.forecast_for_utc.isoformat(),
            "issued_at_utc": row.issued_at_utc.isoformat(),
            "metric": metric,
            "forecast": float(getattr(row, metric)),
            "run_id": state.get('run_id', ''),
            "recorded_at_utc": pd.Timestamp.now(tz='UTC').isoformat(),
            "lead_hours": int((row.forecast_for_utc-row.issued_at_utc).total_seconds()/3600),
            "model_bundle_id": forecast.attrs.get('model_bundle_id', ''),
            "model_version": str(forecast.attrs.get('model_version', 'unregistered')),
            "model_family": forecast.attrs.get('champions', {}).get(metric, 'unknown'),
            "validation_rmse": forecast.attrs.get('validation_rmse', {}).get(metric),
        }
        for row in forecast.itertuples(index=False)
        for metric in METRICS
    ]
    return {"forecast": forecast, "ledger": ledger}


# Conservative public-safety rules.  They are explicit and auditable rather
# than generated by an LLM.  Values are intentionally easy to review in a
# report and can be adjusted without changing the workflow.
ALERT_RULES: tuple[tuple[str, str, float, str], ...] = (
    ("temperature_c", "low", 0.0, "Freezing conditions are expected"),
    ("aqi", "sensitive", 101.0, "AQI is unhealthy for sensitive groups"),
    ("aqi", "high", 151.0, "AQI is unhealthy for the general public"),
    ("aqi", "very_high", 201.0, "AQI is very unhealthy"),
    ("aqi", "hazardous", 301.0, "AQI is hazardous for everyone"),
    ("temperature_c", "high", 40.0, "Extreme heat is expected"),
    ("precipitation_probability_pct", "high", 70.0, "High probability of rain"),
    ("precipitation_mm", "high", 25.0, "Heavy hourly precipitation is expected"),
    ("humidity_pct", "high", 85.0, "Very high humidity is expected; assess it alongside temperature"),
    ("uv_index", "high", 8.0, "Very high UV exposure is expected"),
    ("wind_speed_mps", "high", 15.0, "Strong winds are expected"),
)


def alert_agent(state: AgentState) -> dict[str, Any]:
    forecast = state["forecast"]
    alerts: list[dict[str, Any]] = []
    advice={
        'aqi':('Reduce strenuous outdoor activity.','Avoid prolonged outdoor exertion; follow your existing respiratory care plan.','Move heavy work indoors where possible; use employer-approved respiratory protection and breaks.'),
        'temperature_c':('Avoid temperature extremes and plan sheltered breaks.','Older adults, children and people with chronic conditions should use a temperature-controlled space.','Reschedule heavy work; provide water, shelter and buddy checks.'),
        'precipitation_mm':('Avoid flooded roads and low-lying crossings.','Arrange dry accessible transport and assistance if needed.','Stop exposed work near flooding and electrical hazards.'),
        'precipitation_probability_pct':('Carry rain protection and check travel conditions.','Plan covered transport and keep essential supplies dry.','Prepare covered breaks and review slippery-surface precautions.'),
        'humidity_pct':('Pace outdoor activity and seek ventilation.','Reduce exertion when heat and humidity combine; follow existing care advice.','Use work-rest cycles and ventilation, considering temperature as well as humidity.'),
        'uv_index':('Use shade, protective clothing and sunscreen.','Protect children and people with sun sensitivity from direct exposure.','Schedule exposed work outside peak sun and provide shade and protective clothing.'),
        'wind_speed_mps':('Secure loose objects and avoid exposed routes.','Arrange assistance for mobility and balance limitations outdoors.','Review height, lifting and loose-material tasks; follow site wind limits.'),
    }
    for row in forecast.itertuples(index=False):
        when = pd.Timestamp(row.forecast_for_utc).isoformat()
        for metric, severity, threshold, message in ALERT_RULES:
            value = float(getattr(row, metric))
            if (value <= threshold if severity == 'low' else value >= threshold):
                audience_advice=advice[metric]
                if metric=='aqi' and severity=='sensitive':
                    audience_advice=('Check air quality before prolonged outdoor exertion.',
                        'Shorten outdoor activity and reduce its intensity; follow your existing care plan.',
                        'Plan less strenuous work and additional breaks, following employer exposure controls.')
                elif metric=='aqi' and severity=='very_high':
                    audience_advice=('Avoid prolonged or strenuous outdoor activity; consider moving it indoors.',
                        'Avoid physical activity outdoors and use a temperature-safe space with cleaner air.',
                        'Reschedule demanding outdoor tasks or move them indoors; follow employer exposure controls.')
                elif metric=='aqi' and severity=='hazardous':
                    audience_advice=('Avoid physical activity outdoors and seek a temperature-safe space with cleaner air.',
                        'Remain in a temperature-safe indoor space with cleaner air and limit exertion; follow your existing care plan.',
                        'Move outdoor tasks indoors or postpone them where possible; follow employer exposure and respiratory-protection requirements.')
                alerts.append(
                    {
                        "timestamp_utc": when,
                        "metric": metric,
                        "severity": severity,
                        "threshold": threshold,
                        "value": value,
                        "audiences": ["general_public", "sensitive_groups", "outdoor_workers"],
                        "message": message,
                        "advice_general_public": audience_advice[0],
                        "advice_sensitive_groups": audience_advice[1],
                        "advice_outdoor_workers": audience_advice[2],
                    }
                )
    rank={'low':0,'sensitive':1,'high':2,'very_high':3,'hazardous':4}
    highest={}
    for alert in alerts:
        key=(alert['timestamp_utc'],alert['metric'])
        if key not in highest or rank[alert['severity']]>rank[highest[key]['severity']]:
            highest[key]=alert
    return {"alerts": list(highest.values())}


def aqi_category(value: float) -> str:
    for boundary,label in ((301,'hazardous'),(201,'very unhealthy'),(151,'unhealthy'),
                           (101,'unhealthy for sensitive groups'),(51,'moderate')):
        if value>=boundary:
            return label
    return 'good'


def report_quality_issues(forecast: pd.DataFrame, report: str) -> list[str]:
    text=' '.join(report.lower().split())
    issues=[]
    required={'temperature':r'\btemperatures?\b|°\s*c','precipitation':r'\brain(?:fall)?\b|\bprecipitation\b',
              'humidity':r'\bhumidity\b','UV':r'\buv\b|\bultraviolet\b','wind':r'\bwinds?\b',
              'AQI':r'\baqi\b|\bair\s+quality\b'}
    for label,pattern in required.items():
        if not re.search(pattern,text):
            issues.append(f'missing {label} coverage')
    if not re.search(r'\bmm\b',text):
        issues.append('missing precipitation amount in mm')
    peak=float(forecast.aqi.max())
    category=aqi_category(peak)
    if category not in text:
        issues.append(f'missing peak AQI category: {category}')
    if peak<301 and 'hazardous' in text:
        issues.append('hazardous AQI label exceeds the forecast category')
    if peak<201 and 'very unhealthy' in text:
        issues.append('very unhealthy AQI label exceeds the forecast category')
    if peak<101 and 'unhealthy' in text:
        issues.append('unhealthy AQI label exceeds the forecast category')
    return issues


def report_fact_lines(forecast: pd.DataFrame, alerts: list[dict[str, Any]]) -> list[str]:
    first,last=forecast.iloc[0],forecast.iloc[-1]
    lines=[
        f"Lahore weather report for {pd.Timestamp(first.forecast_for_utc):%Y-%m-%d %H:%M} to {pd.Timestamp(last.forecast_for_utc):%Y-%m-%d %H:%M} UTC.",
        f"Temperatures range from {forecast.temperature_c.min():.1f}°C to {forecast.temperature_c.max():.1f}°C.",
        f"Peak rain probability is {forecast.precipitation_probability_pct.max():.0f}% with up to {forecast.precipitation_mm.max():.2f} mm per hour; peak UV index is {forecast.uv_index.max():.1f}.",
        f"AQI ranges from {forecast.aqi.min():.0f} to {forecast.aqi.max():.0f}, with peak air quality classified as {aqi_category(float(forecast.aqi.max()))}; humidity ranges from {forecast.humidity_pct.min():.0f}% to {forecast.humidity_pct.max():.0f}%.",
        f"Peak wind speed is {forecast.wind_speed_mps.max():.1f} m/s; the final-hour direction is {forecast.wind_direction_deg.iloc[-1]:.0f} degrees.",
    ]
    if alerts:
        lines.append(f"There are {len(alerts)} threshold alerts. Check the alert panel before outdoor activity.")
        lines.append('Configured hazards: '+ '; '.join(sorted({a['message'] for a in alerts}))+'.')
    else:
        lines.append('No configured hazard thresholds are exceeded in this forecast.')
    return lines


def weather_report_agent(state: AgentState) -> dict[str, Any]:
    forecast = state["forecast"]
    first = forecast.iloc[0]
    last = forecast.iloc[-1]
    alerts = state.get("alerts", [])
    previous = state.get('previous_state', {})
    today = pd.Timestamp.now(tz='UTC').date().isoformat()
    temperature = forecast["temperature_c"].astype(float)
    rain_peak = float(forecast["precipitation_probability_pct"].max())
    uv_peak = float(forecast["uv_index"].max())
    lines=report_fact_lines(forecast,alerts)
    fallback_report = " ".join(lines)
    prompt = (
        "You are the AgentWeather Weather Report Agent for Lahore. Write a concise "
        "news-style report in 4 to 6 sentences using only the supplied facts. "
        "Do not invent values, locations, or warnings. Preserve the highest AQI severity; "
        "if the fixed-rule alerts say hazardous, explicitly call the air quality hazardous. Mention the forecast window, "
        "temperature, rain probability AND amount, UV, AQI, humidity, wind speed AND direction, and alerts.\n"
        f"The peak AQI category is {aqi_category(float(forecast.aqi.max()))}; do not use a more severe category.\n\n"
        f"Forecast window (UTC): {lines[0]}\n"
        f"Temperature: {temperature.min():.1f} to {temperature.max():.1f} C\n"
        f"Peak rain probability: {rain_peak:.0f}%\n"
        f"Peak UV index: {uv_peak:.1f}\n"
        f"AQI range: {forecast.aqi.min():.0f} to {forecast.aqi.max():.0f}\n"
        f"Humidity range: {forecast.humidity_pct.min():.0f}% to {forecast.humidity_pct.max():.0f}%\n"
        f"Precipitation maximum: {forecast.precipitation_mm.max():.1f} mm per hour\n"
        f"Peak wind speed: {forecast.wind_speed_mps.max():.1f} m/s; final-hour direction: {forecast.wind_direction_deg.iloc[-1]:.0f} degrees\n"
        f"Alerts: {len(alerts)}\n"
        f"Alert messages: {[item['message'] for item in alerts[:8]] or ['none']}"
    )
    signature = hashlib.sha256((forecast.to_json(date_format='iso', orient='records')+
                                json.dumps(alerts, sort_keys=True)).encode()).hexdigest()
    if (previous.get('report_date') == today and previous.get('report_signature') == signature
            and previous.get('report') and previous.get('report_provider_status') == 'success'
            and not report_quality_issues(forecast,previous['report'])):
        return {'report': previous['report'], 'report_date': today, 'report_signature': signature}
    report, llm_call = _groq_report(prompt, fallback_report)
    issues=report_quality_issues(forecast,report)
    if issues:
        llm_call['status']='failed'
        llm_call['error']='Report quality check: '+'; '.join(issues)
        report=fallback_report
    return {"report": report, "_llm_call": llm_call, 'report_date':today, 'report_signature': signature}


def _groq_report(prompt: str, fallback_report: str) -> tuple[str, dict[str, Any]]:
    """Generate a report with Groq when configured, otherwise use the fallback.

    The implementation intentionally uses the standard library, so enabling the
    optional free-tier call does not add a paid SDK or a new runtime dependency.
    Any timeout, rate limit, invalid key, or malformed response is recorded and
    falls back to the deterministic report.
    """

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    # Default to the model currently available in the project's Groq account.
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    if not api_key or api_key.lower().startswith(("replace_", "your_")):
        return fallback_report, {
            "provider": "groq",
            "model": model,
            "status": "not_configured",
            "latency_ms": 0.0,
            "prompt": prompt,
            "response": fallback_report,
            "error": None,
        }

    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_completion_tokens": 1500,
            **({'reasoning_effort':'low'} if 'gpt-oss' in model else {}),
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "AgentWeather/2.0",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get('choices'), list) or not payload['choices']:
            raise ValueError('Groq returned no choices')
        choice = payload['choices'][0]
        message = choice.get('message') if isinstance(choice, dict) else None
        content = message.get('content') if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError('Groq returned non-text content')
        content = content.strip()
        content = '\n'.join(line.rstrip() for line in content.splitlines())
        if not content:
            raise ValueError("Groq returned an empty response")
        return content, {
            "provider": "groq",
            "model": model,
            "status": "success",
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "prompt": prompt,
            "response": content,
            "error": None,
        }
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        detail = exc.read().decode('utf-8',errors='replace')[:1500] if isinstance(exc,urllib.error.HTTPError) else str(exc)
        return fallback_report, {
            "provider": "groq",
            "model": model,
            "status": "failed",
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "prompt": prompt,
            "response": fallback_report,
            "error": f"{type(exc).__name__}: {detail}",
        }


def _drift_score(live: pd.Series, training: pd.Series) -> float:
    baseline = float(training.std(ddof=0))
    if baseline == 0 or not np.isfinite(baseline):
        baseline = max(abs(float(training.mean())), 1.0)
    return abs(float(live.mean()) - float(training.mean())) / baseline


def drift_agent(state: AgentState) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    checks=[]
    threshold = 3.0
    training = state.get("training_features")
    live = state.get("live_features")
    if training is not None and live is not None:
        for metric in sorted(set(training.select_dtypes(include=[np.number]).columns).intersection(live.columns)):
            if metric.startswith('target_'):
                continue
            if metric not in training or metric not in live:
                continue
            score = _drift_score(live[metric].dropna(), training[metric].dropna())
            checks.append({'metric':metric,'type':'data','score':score,'threshold':threshold})
            if score >= threshold:
                events.append(
                    {
                        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                        "metric": metric,
                        "drift_type": "data",
                        "score": score,
                        "threshold": threshold,
                        "action_taken": "request_training",
                    }
                )

    validation = state.get("validation_metrics", {})
    forecast = state["forecast"]
    if "recent_errors" in state:
        recent_errors = state["recent_errors"]
        for metric, error in recent_errors.items():
            if metric not in validation:
                continue
            baseline = float(validation[metric])
            ratio = float(error)/max(baseline, 1e-8)
            checks.append({'metric':metric,'type':'model','score':ratio,'threshold':1.5,
                           'forecast_identity':state.get('monitoring_details', {}).get(metric, {})})
            if ratio >= 1.5:
                events.append(
                    {
                        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                        "metric": metric,
                        "drift_type": "model",
                        "score": ratio,
                        "threshold": 1.5,
                        "action_taken": "request_training",
                    }
                )
    return {"drift_events": events, "retrain_requested": bool(events), 'drift_checks':checks}


def _sequential_graph(state: AgentState) -> AgentState:
    for name, node in (
        ("forecast", forecast_agent),
        ("alert", alert_agent),
        ("weather_report", weather_report_agent),
        ("drift", drift_agent),
    ):
        state.update(_call(name, state, node))
    return state


def _run_graph(state: AgentState) -> AgentState:
    """Use LangGraph when available, otherwise keep the local fallback."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return _sequential_graph(state)

    builder = StateGraph(AgentState)
    nodes = (
        ("forecast", forecast_agent),
        ("alert", alert_agent),
        ("weather_report", weather_report_agent),
        ("drift", drift_agent),
    )
    for name, fn in nodes:
        builder.add_node(name, lambda current, fn=fn, name=name: _call(name, current, fn))
    builder.add_edge(START, "forecast")
    builder.add_edge("forecast", "alert")
    builder.add_edge("alert", "weather_report")
    builder.add_edge("weather_report", "drift")
    builder.add_edge("drift", END)
    return builder.compile().invoke(state)


def run_agent_graph(
    forecast: pd.DataFrame | None,
    *,
    output_dir: str | Path = "artifacts/agent_logs",
    training_features: pd.DataFrame | None = None,
    live_features: pd.DataFrame | None = None,
    validation_metrics: Mapping[str, float] | None = None,
    recent_errors: Mapping[str, float] | None = None,
    forecast_builder: Callable | None = None,
    checkpoint_path: str | Path | None = None,
    monitoring_details: dict[str, Any] | None = None,
) -> AgentRunSummary:
    """Run the four agents and persist all required audit logs."""
    checkpoint = Path(checkpoint_path) if checkpoint_path else Path(output_dir)/'state.json'
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('forecast_ledger', 'agent_calls', 'failure_log', 'drift_log'):
        (destination/f'{name}.jsonl').touch(exist_ok=True)
    if not (destination/'alerts.json').exists():
        (destination/'alerts.json').write_text('[]', encoding='utf-8')
    previous = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else {}
    state: AgentState = {
        "forecast": forecast,
        "training_features": training_features,
        "live_features": live_features,
        "validation_metrics": validation_metrics or {},
        "recent_errors": recent_errors or {},
        "agent_calls": [],
        "failure_log": [],
        'previous_state':previous,
        'forecast_builder':forecast_builder,
        'audit_dir':str(destination),
        'run_id':uuid.uuid4().hex,
        'monitoring_details':monitoring_details or {},
    }
    result = _run_graph(state)
    saved = {'report':result['report'],'report_date':result.get('report_date',previous.get('report_date')),
             'report_signature':result.get('report_signature'),
             'report_provider_status':result.get('_llm_call',{}).get('status',previous.get('report_provider_status')),
             'alert_signature':[list(x) for x in sorted({(a['metric'],a['severity']) for a in result.get('alerts',[])})],
             'alerts':result.get('alerts',[]),'drift_events':result.get('drift_events',[]),
             'drift_checks':result.get('drift_checks',[]),
             'last_run_utc':pd.Timestamp.now(tz='UTC').isoformat(),
             'retrain_requested':result.get('retrain_requested',False),
             'previous_run_utc':previous.get('last_run_utc')}
    result['ledger'][-1]['state_snapshot']=json.dumps(saved)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    checkpoint.write_text(json.dumps(saved,indent=2),encoding='utf-8')
    (destination/'run_summary.json').write_text(json.dumps(saved,indent=2),encoding='utf-8')
    _append_jsonl(destination / "forecast_ledger.jsonl", result["ledger"])
    (destination / "alerts.json").write_text(
        json.dumps(result.get("alerts", []), indent=2, default=str), encoding="utf-8"
    )
    (destination / "weather_report.txt").write_text(result["report"] + "\n", encoding="utf-8")
    return AgentRunSummary(
        forecast_rows=len(result["forecast"]),
        alert_count=len(result.get("alerts", [])),
        drift_count=len(result.get("drift_events", [])),
        retrain_requested=bool(result.get("retrain_requested", False)),
        report=result["report"],
        output_dir=destination,
    )
