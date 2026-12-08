"""Home Assistant setup checks and history-based dataset date suggestions."""
from collections import Counter
from .config import FORECAST_HISTORY_MAX_DAYS, solar_banks
from datetime import timedelta
import pandas as pd
import pvlib
from .sources import HomeAssistant
from .ha_inputs import numeric_value, history_values, state_available

POWER_UNITS = {'W', 'kW'}


def _timestamp(value):
    if isinstance(value, (int, float)):
        return pd.to_datetime(value, unit='ms' if value > 1e11 else 's', utc=True)
    return pd.to_datetime(value, utc=True)


def _coverage(ha, ids, start, end, period, include_times=False):
    if not ids:
        return {}
    try:
        raw = ha.statistics(ids, start, end, period)
    except Exception:
        # Recorder statistics may be disabled; live-state checks can still work.
        raw = {}
    result = {}
    for entity in ids:
        rows = raw.get(entity, [])
        times = [_timestamp(row['start']) for row in rows
                 if row.get('start') is not None and (row.get('mean') is not None or row.get('sum') is not None)]
        source = 'recorder statistics'
        if not times:
            # Some valid power sensors have state history but no long-term statistics.
            source = 'state history'
            try:
                history_start = max(start, end - pd.Timedelta(days=30)) if include_times else start
                groups = ha.history(entity, history_start, end)
                pieces = [(_timestamp(row.get('last_updated') or row.get('last_changed')), numeric_value(row))
                          for group in groups for row in group
                          if (row.get('last_updated') or row.get('last_changed'))]
                if pieces:
                    # States hold between changes; unavailable transitions end coverage.
                    samples = history_values(pieces, history_start, end, '5min' if period == '5minute' else '1h')
                    samples = samples.loc[(samples.index >= history_start) & (samples.index < end)]
                    times = samples.dropna().index.tolist()
            except Exception:
                source = 'history unavailable'
        result[entity] = {
            'rows': len(times),
            'first': min(times).isoformat() if times else None,
            'last': max(times).isoformat() if times else None,
            'period': period,
            'source': source,
        }
        if include_times:
            result[entity]['times'] = set(times)
    return result


def forecast_training_window(settings, dataset_id, options, ha=None, now=None):
    kind = 'load' if dataset_id == 'load' else 'solar'
    bank = next((bank for bank in solar_banks(settings) if dataset_id == 'solar-'+bank.id), None)
    if kind == 'solar' and bank is None:
        raise ValueError('Choose a solar model for the current sensor mode')
    if not options.entities:
        return {'reason': 'Select sensors to estimate the training window.'}
    if not settings.ha_token:
        return {'reason': 'Connect to Home Assistant for suggested dates.'}
    now = now if now is not None else pd.Timestamp.now(tz='UTC')
    end = now.tz_convert(settings.timezone).normalize()
    start = end - pd.DateOffset(days=FORECAST_HISTORY_MAX_DAYS)
    if options.mode == 'growing' and options.start_date:
        start = pd.Timestamp(options.start_date, tz=settings.timezone)
    if bank and bank.history_start:
        start = max(start, pd.Timestamp(bank.history_start, tz=settings.timezone))
    if start >= end:
        return {'reason': 'Choose a history start on or before the last completed day.'}
    ids = list(dict.fromkeys(options.entities))
    coverage = _coverage(ha or HomeAssistant(settings), ids, start, end, 'hour', include_times=True)
    timestamps = [coverage[entity]['times'] for entity in ids]
    available = set.intersection(*timestamps) if options.combine == 'sum' else set.union(*timestamps)
    counts = Counter(hour.tz_convert(settings.timezone).date() for hour in available if start <= hour < end)
    # Coverage is a preview. Dataset preparation still checks cleaned readings and complete forecast windows.
    days = sorted(day for day, count in counts.items() if count >= (18 if kind == 'load' else 6))
    if not days:
        return {'reason': 'No days with enough readings were found for these sensors.'}
    first, last = days[0], days[-1]
    suggested_days = max(11, min(365, (end.date()-first).days))
    if len(days) >= 11:
        suggested_days = max(suggested_days, (end.date()-days[-11]).days)
    result = {'first_date': first.isoformat(), 'suggested_history_days': suggested_days}
    if options.mode == 'rolling':
        first = max(first, end.date() - timedelta(days=options.history_days or suggested_days))
        last = end.date() - timedelta(days=1)
    elif options.start_date:
        first = start.date()
    usable = [day for day in days if day >= first]
    if len(usable) < 11:
        return {**result, 'reason': 'Choose a window with at least seven recorded training days and four validation days.'}
    validation_target = min(56, max(4, (len(usable)+4)//5), len(usable)-7)
    validation_start = max(usable[-validation_target], last-timedelta(days=55))
    if sum(day >= validation_start for day in usable) < 4:
        return {**result, 'reason': 'The latest 56 days need at least four days with enough readings for validation.'}
    return {**result, 'validation_days': (last-validation_start).days+1, 'dates': {
        'train_start': first.isoformat(), 'train_end': (validation_start-timedelta(days=1)).isoformat(),
        'validation_start': validation_start.isoformat(), 'validation_end': last.isoformat(),
    }}


def _suggestion(ids, coverage, now, timezone, validation_days, max_days):
    histories = [coverage.get(entity) for entity in ids]
    if not histories or any(not item or not item['rows'] for item in histories):
        return {'reason': 'Recorded history is missing for one or more required sensors.'}
    first = max(_timestamp(item['first']) for item in histories)
    last = min(_timestamp(item['last']) for item in histories)
    first_local = first.tz_convert(timezone)
    first_day = first_local.date() + (timedelta(days=1) if first_local.time().isoformat() != '00:00:00' else timedelta())
    last_day = min(last.tz_convert(timezone).date(), now.tz_convert(timezone).date() - timedelta(days=1))
    validation_start = last_day - timedelta(days=validation_days - 1)
    train_start = max(first_day, last_day - timedelta(days=max_days - 1))
    if (validation_start - train_start).days < 7:
        return {'reason': 'At least seven training days before the validation period are needed.'}
    return {
        'train_start': train_start.isoformat(),
        'train_end': (validation_start - timedelta(days=1)).isoformat(),
        'validation_start': validation_start.isoformat(),
        'validation_end': last_day.isoformat(),
    }


def inspect_setup(settings, ha=None, now=None):
    if not settings.ha_token:
        return {'roles': [], 'suggestions': {}, 'message': 'Enter a Home Assistant token to check sensors.'}
    ha = ha or HomeAssistant(settings)
    now = now if now is not None else pd.Timestamp.now(tz='UTC')
    states = {row['entity_id']: row for row in ha.states()}
    night = pvlib.solarposition.get_solarposition(pd.DatetimeIndex([now]), settings.latitude, settings.longitude).apparent_elevation.iloc[0] <= 0
    specs = [
        ('consumption', 'Live home consumption', settings.consumption_entity, POWER_UNITS, True),
        ('battery_power', 'Battery I/O power', settings.battery_power_entity, POWER_UNITS, True),
        ('battery_soc', 'Battery state of charge', settings.battery_soc_entity, {'%'}, True),
        ('solar_ct', 'Solar monitoring', settings.solar_ct_entity, POWER_UNITS, True),
    ]
    specs.extend((f'history:{i}', 'Consumption history source', entity, POWER_UNITS|{'Wh','kWh'}, False)
                 for i, entity in enumerate(settings.historical_consumption_entities) if entity)
    specs.extend((f'bank:{bank.id}', f'Solar bank: {bank.name}', bank.entity, POWER_UNITS, True)
                 for bank in solar_banks(settings))
    unique = list(dict.fromkeys(entity for _, _, entity, _, _ in specs if entity))
    battery_ids = [entity for entity in (settings.battery_power_entity, settings.battery_soc_entity) if entity]
    hourly_ids = [entity for entity in unique if entity not in battery_ids]
    start = now - pd.Timedelta(days=30)
    coverage = {**_coverage(ha, hourly_ids, start, now, 'hour'),
                **_coverage(ha, list(dict.fromkeys(battery_ids)), start, now, '5minute')}
    load_ids=[e for e in settings.historical_consumption_entities if e]
    long_coverage=_coverage(ha,load_ids,now-pd.Timedelta(days=365*5),now,'hour')
    roles = []
    for key, label, entity, expected, live in specs:
        state = states.get(entity)
        unit = state.get('attributes', {}).get('unit_of_measurement', '') if state else ''
        value = state.get('state') if state else None
        history = coverage.get(entity, {'rows': 0, 'first': None, 'last': None, 'period': None, 'source': None})
        if not live:
            status = 'historical_only'
        elif not entity or not state:
            status = 'missing'
        elif night and (key=='solar_ct' or key.startswith('bank:')) and not state_available(state):
            status = 'nighttime'
        elif unit not in expected:
            status = 'wrong_unit'
        elif value in ('unknown', 'unavailable', None, ''):
            status = 'unavailable'
        elif numeric_value(state) is None:
            status = 'invalid_value'
        else:
            status = 'ok'
        roles.append({'key': key, 'label': label, 'entity': entity, 'status': status,
                      'value': value, 'unit': unit, 'history': history})
    suggestions = {}
    load_ids = [entity for entity in settings.historical_consumption_entities if entity]
    # Spliced replacement sensors can contribute different parts of the date range.
    if load_ids:
        available = [long_coverage[entity] for entity in load_ids if long_coverage.get(entity, {}).get('rows')]
        if available:
            combined = {'rows': sum(item['rows'] for item in available),
                        'first': min(item['first'] for item in available),
                        'last': max(item['last'] for item in available)}
            suggestions['load'] = _suggestion(['combined'], {'combined': combined}, now, settings.timezone, 28, 365*5)
    suggestions.setdefault('load', {'reason': 'No consumption history was found in the last 30 days.'})
    for bank in solar_banks(settings):
        suggestions[f'solar:{bank.id}'] = _suggestion([bank.entity], coverage, now, settings.timezone, 10, 30)
    suggestions['battery'] = _suggestion(battery_ids, coverage, now, settings.timezone, 3, 14)
    return {'roles': roles, 'suggestions': suggestions, 'window_days': 30,'load_history_years':5,'load_suggestion_basis':'Recorder coverage only; preparation verifies normal-use complete forecast windows before fitting'}
