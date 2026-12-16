"""Compare pre-window advice with subsequent local Home Assistant snapshots."""
import sqlite3
import numpy as np
import pandas as pd
from .battery import additional_imports, simulate_paths, inside, window_day, DELIVERY_TOLERANCE_KWH, IMPORT_TOLERANCE_KWH, RESERVE_TOLERANCE_SOC
from .config import Settings, DATA, read_json, write_json

STORE = 'battery-outcomes'


def capture(settings, forecast, now):
    window = forecast.get('planned_export_window')
    if not forecast.get('ready') or not window:
        return
    start = pd.Timestamp(window['start'])
    if not now < start <= pd.Timestamp(forecast['valid_until']):
        return
    # Freeze the exact charging limits and any allowance already used at issue.
    charging = {}
    for row in forecast['forecast']:
        if not row['charging_window']:
            continue
        local = pd.Timestamp(row['time']).tz_convert(settings.timezone)
        for i, w in enumerate(settings.charging_windows):
            if inside(local, w.start, w.end):
                key = f'{i}:{window_day(local,w)}'
                remaining = max(0, w.limit_kwh - forecast['used_window_allowance_kwh'].get(key, 0))
                period = charging.setdefault(key, dict(start=row['time'], limit=remaining))
                period['end'] = (pd.Timestamp(row['time']) + pd.Timedelta(hours=row['hours'])).isoformat()
                break
    plans = {k:dict(target_kwh=p['requested_export_kwh'], expected_kwh=p['modeled_export_kwh'],
                    windows=p['export_windows'], **p['outcomes']) for k,p in forecast['soc_projections'].items()}
    inputs = dict(entities=[settings.consumption_entity, settings.solar_ct_entity,
                            settings.battery_power_entity, settings.battery_soc_entity],
                  sign=read_json('model-battery',{}).get('power_sign',1),
                  gap_seconds=max(300,3*settings.live_interval_seconds), charging=list(charging.values()))
    # Freeze only simulation inputs. Never store connection credentials here.
    inputs['replay']=dict(settings=settings.model_dump(include={'timezone','export_windows','charging_windows',
        'minimum_soc','reserve_kwh','battery_capacity_kwh','battery_charge_limit_kw','battery_discharge_limit_kw'}),
        soc=forecast['live']['soc'],calibration=forecast['calibration'],usage=forecast['used_window_allowance_kwh'],
        rows=[dict(time=r['time'],hours=r['hours']) for r in forecast['forecast']])
    return dict(import_risk_percent=settings.import_risk_percent,issued=forecast['updated_at'], start=window['start'], end=window['end'],
                horizon_end=forecast['export_policy']['safety_end'], plans=plans, inputs=inputs,
                reserve_soc=min(100,settings.minimum_soc+100*settings.reserve_kwh/settings.battery_capacity_kwh),
                minimum_soc=settings.minimum_soc)


def readings(inputs, start, end):
    """Use synchronized, unit-checked readings. Allow only short holds between polls."""
    gap = pd.Timedelta(seconds=inputs['gap_seconds'])
    entities = inputs['entities']
    with sqlite3.connect(DATA/'history.sqlite') as db:
        rows = db.execute('SELECT time,entity,value,unit FROM samples WHERE time BETWEEN ? AND ? AND entity IN (?,?,?,?)',
                          ((start-gap).isoformat(),end.isoformat(),*entities)).fetchall()
    raw = pd.DataFrame(rows,columns=['time','entity','value','unit'])
    raw['time'] = pd.to_datetime(raw.time,utc=True,format='mixed')
    valid = np.where(raw.entity==entities[-1],raw.unit=='%',raw.unit.isin(['W','kW']))
    raw['value'] = raw.value.where(valid) / np.where(raw.unit=='W',1000,1)
    frame = raw.pivot(index='time',columns='entity',values='value').reindex(columns=entities).astype(float)
    frame.columns = ['load','solar','battery','soc']
    frame.battery *= inputs['sign']
    frame = frame.where(np.isfinite(frame))
    frame.soc = frame.soc.where(frame.soc.between(0,100))
    power = frame[['load','solar','battery']].dropna()
    net = power.load - power.solar - power.battery
    # Solar surplus alone is not battery export. Home demand takes priority.
    export = np.minimum(power.battery.clip(lower=0),(-net).clip(lower=0))
    return export, net.clip(lower=0), frame.soc.dropna(), power.load-power.solar


def covered(series, start, end, gap):
    prior = series.loc[:start].tail(1)
    values = series.loc[(series.index>start)&(series.index<=end)]
    if prior.empty or start-prior.index[0]>gap:
        return
    held = pd.concat([prior,values])
    if end-held.index[-1]>gap or held.index.to_series().diff().max()>gap:
        return
    return held


def energy(power, start, end):
    """Clip each held power reading to the requested time interval."""
    edges = power.index.union(pd.DatetimeIndex([start,end])).sort_values()
    edges = edges[(edges>=start)&(edges<=end)]
    hours = (edges[1:]-edges[:-1]).total_seconds()/3600
    return float(power.reindex(edges[:-1],method='ffill').to_numpy() @ hours)


def replay(inputs,plan,demand):
    settings=Settings(**inputs['settings'])
    rows=inputs['rows']
    edges=pd.DatetimeIndex([r['time'] for r in rows])
    edges=edges.append(pd.DatetimeIndex([edges[-1]+pd.Timedelta(hours=rows[-1]['hours'])]))
    times=demand.index.union(edges).sort_values()
    duration=(times[1:]-times[:-1]).total_seconds()/3600
    cumulative=np.r_[0,np.cumsum(demand.reindex(times[:-1],method='ffill').to_numpy()*duration)]
    hours=np.array([r['hours'] for r in rows])
    net=np.diff(cumulative[times.get_indexer(edges)])/hours
    cal=inputs['calibration']
    def imports(schedule):
        return simulate_paths(settings,rows,net[None,:],inputs['soc'],cal['charge_efficiency'],
            cal['discharge_efficiency'],inputs['usage'],export_schedule=schedule,standby_kw=cal['standby_kw'])[1]
    schedule={edges.get_loc(pd.Timestamp(w['start'])):w['requested_export_kwh'] for w in plan['windows']}
    return float(additional_imports(imports(schedule),imports({}),hours)[0])


def settle(record, now):
    inputs = record['inputs']
    start, end, finish = (pd.Timestamp(record[k]) for k in ('start','end','horizon_end'))
    issued = pd.Timestamp(record['issued'])
    gap = pd.Timedelta(seconds=inputs['gap_seconds'])
    if now>=end and 'export_kwh' not in record:
        export,_,_,_ = readings(inputs,start,end)
        power = covered(export,start,end,gap)
        actual = energy(power,start,end) if power is not None else None
        record['export_kwh'] = actual
        for plan in record['plans'].values():
            target = plan['target_kwh']
            plan['delivered'] = actual+DELIVERY_TOLERANCE_KWH>=target if actual is not None and target>0 else None
    if now<finish:
        return
    export,imports,soc,demand = readings(inputs,issued,finish)
    charge = covered(soc,issued,finish,gap)
    power = covered(imports,issued,finish,gap)
    record['lowest_soc'] = record['reserve_breached'] = record['minimum_reached'] = None
    record['unexpected_import_kwh'] = record['unexpected_import'] = None
    if charge is not None:
        low = float(charge.min())
        record.update(lowest_soc=low, reserve_breached=low+RESERVE_TOLERANCE_SOC<record['reserve_soc'],
                      minimum_reached=low<=record['minimum_soc']+RESERVE_TOLERANCE_SOC)
    if power is not None:
        excess = energy(power,issued,finish)
        for period in inputs['charging']:
            allowed = energy(power,pd.Timestamp(period['start']),pd.Timestamp(period['end']))
            excess -= min(allowed,period['limit'])
        record.update(unexpected_import_kwh=max(0,excess), unexpected_import=excess>IMPORT_TOLERANCE_KWH)
        for plan in record['plans'].values():
            # Each target is capped in the simulator. Cap measured deliveries too.
            shortfall = 0.
            for window in plan['windows']:
                measured = energy(export,pd.Timestamp(window['start']),pd.Timestamp(window['end']))
                shortfall += max(0,window['requested_export_kwh']-measured)
            plan['shortfall_kwh'] = shortfall
            if charge is not None:
                plan['schedule_success'] = (shortfall<=DELIVERY_TOLERANCE_KWH
                                            and not record['reserve_breached'] and not record['unexpected_import'])
    actual=covered(demand,issued,finish,gap)
    if 'replay' in inputs and actual is not None:
        plan=record['plans']['recommended']
        extra=replay(inputs['replay'],plan,actual)
        plan.update(replayed_extra_kwh=extra,replayed_extra=extra>IMPORT_TOLERANCE_KWH)
    del record['inputs']


def update(settings, forecast):
    now = pd.Timestamp.now(tz='UTC')
    records = read_json(STORE,[])
    issue = capture(settings,forecast,now)
    if issue:
        records = [issue]+[r for r in records if r['start']!=issue['start']][:29]
    changed = bool(issue)
    for record in records:
        if 'inputs' not in record:
            continue
        due = record['horizon_end'] if 'export_kwh' in record else record['end']
        if now>=pd.Timestamp(due):
            settle(record,now)
            changed = True
    if changed:
        write_json(STORE,records)


def report():
    records = [{k:v for k,v in r.items() if k!='inputs'} for r in read_json(STORE,[])]
    plans = {}
    for key in ('none','recommended'):
        metrics = {}
        for metric,prediction in [('replayed_extra','additional_import_probability'),('schedule_success','schedule_success_probability'),('delivered','window_delivery_probability'),('reserve_breached','reserve_breach_probability'),
                                  ('minimum_reached','minimum_soc_probability'),('unexpected_import','unexpected_import_probability')]:
            pairs = []
            for r in records:
                if key not in r['plans']:continue
                plan = r['plans'][key]
                actual = plan.get(metric,r.get(metric))
                if actual is not None and plan.get(prediction) is not None:
                    pairs.append((plan[prediction],actual))
            if pairs:
                predicted,observed = np.asarray(pairs,float).T
                metrics[metric] = dict(samples=len(pairs),predicted=float(predicted.mean()),observed=float(observed.mean()))
        plans[key] = metrics
    return dict(records=records,plans=plans)
