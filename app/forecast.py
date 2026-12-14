import joblib, numpy as np, pandas as pd
from .config import DATA, read_json, solar_banks
from .sources import HomeAssistant, Calendar, consumption_weather, solar_weather, LIVE_WEATHER_MAX_AGE
from .datasets import features, bank_features, splice
from .models import model_ready
from .ha_inputs import snapshot_age
from .forecast_policy import record_issue,settled_records,recent_correction,SETTLEMENT_HOURS
from .load_training import LoadPredictor
from .quality import QUALITY_POLICY, active_policy, LOAD_PIPELINE, quality_frame, target_bounds, load_context_metadata, attach_load_context
from .uncertainty import energy_scenarios
from .battery import (inside, export_active, export_rate, window_day, simulate_paths, allowances, acceptable, recovery_check, export_periods, plan_exports, confident_amount,
                      POLICY, IMPORT_TOLERANCE_KWH, RESERVE_TOLERANCE_SOC, DELIVERY_TOLERANCE_KWH)

SOC_MAX_AGE = pd.Timedelta(minutes=15)

def simulate(settings, rows, initial_soc, eta_c, eta_d, export_kwh=0, export_cutoff=None, used_allowance=None, export_schedule=None, standby_kw=0.):
    """Format a single path from the shared battery engine for existing callers."""
    net=np.asarray([r['net_demand_kw'] for r in rows],float).reshape(1,-1)
    soc,outside,delivered,flows=simulate_paths(settings,rows,net,initial_soc,eta_c,eta_d,used_allowance,
                                             export_kwh,export_cutoff,record_flows=True,export_schedule=export_schedule,standby_kw=standby_kw)
    rounded={'grid_import_kw','battery_export_kw','charge_kw','discharge_kw'}
    result=[]
    for i,row in enumerate(rows):
        values={key:round(float(array[0,i]),3) if key in rounded else float(array[0,i]) for key,array in flows.items()}
        result.append({**row,'soc':float(soc[0,i]),**values})
    outside_import=sum(float(outside[0,i])*row['hours'] for i,row in enumerate(rows))
    return result,outside_import,float(delivered[0])

def stored_excess(settings,rows,soc,eta_c,eta_d,used_allowance):
    """Stored energy from the shared counterfactual search."""
    net=np.asarray([r['net_demand_kw'] for r in rows],float).reshape(1,-1)
    stored,_=allowances(settings,rows,net,soc,eta_c,eta_d,used_allowance,None)
    return float(stored[0])

def excess(settings,rows,soc,eta_c,eta_d,used_allowance):
    # Export only in the first current/upcoming ToU window.
    peak=[i for i,r in enumerate(rows) if export_active(pd.Timestamp(r['time']).tz_convert(settings.timezone),settings)]
    if not peak:return 0.,simulate(settings,rows,soc,eta_c,eta_d,used_allowance=used_allowance)[0]
    last=peak[0]
    while last+1 in peak:last+=1
    cutoff=pd.Timestamp(rows[last]['time'])+pd.Timedelta(hours=rows[last]['hours'])
    net=np.asarray([r['net_demand_kw'] for r in rows],float).reshape(1,-1)
    _,exported=allowances(settings,rows,net,soc,eta_c,eta_d,used_allowance,cutoff,include_stored=False)
    amount=float(exported[0])
    path,_,_=simulate(settings,rows,soc,eta_c,eta_d,amount,cutoff,used_allowance)
    return amount,path

def allowance_used(settings, now):
    """Estimate actual charging-window import from measured load, solar and battery I/O."""
    local=now.tz_convert(settings.timezone)
    active={f'{i}:{window_day(local,w)}':w.limit_kwh for i,w in enumerate(settings.charging_windows) if inside(local,w.start,w.end)}
    if not active:return {}
    calibration=read_json('model-battery',{})
    sign=calibration.get('power_sign',1)
    start=local.normalize()-pd.Timedelta(days=1)
    try:
        frame=HomeAssistant(settings,timeout=15).frame([settings.consumption_entity,settings.solar_ct_entity,settings.battery_power_entity],start.tz_convert('UTC'),now,'5minute')
        use={}
        for t,row in frame.dropna().iterrows():
            tl=t.tz_convert(settings.timezone)
            imported=max(0,row[settings.consumption_entity]-row[settings.solar_ct_entity]-row[settings.battery_power_entity]*sign)/12
            for i,w in enumerate(settings.charging_windows):
                if inside(tl,w.start,w.end):
                    key=f'{i}:{window_day(tl,w)}'; use[key]=use.get(key,0)+imported; break
        # No past records during an already started window: assume its allowance used.
        return {key:use.get(key,limit) for key,limit in active.items()}
    except Exception:
        return active

SCENARIOS={
    'low':{'name':'Conservative','confidence':.9},
    'middle':{'name':'Middle','confidence':.5},
    'high':{'name':'Optimistic','confidence':.1},
}


def safety_end(settings,now):
    """Protect the full configured forecast period."""
    return now+pd.Timedelta(hours=settings.horizon_hours)


def forecast_end(settings,now):
    return safety_end(settings,now)


def project(settings,rows,soc,eta_c,eta_d,usage,trusted,periods,standby_kw=0.):
    """Evaluate each fixed export schedule on the same complete sampled paths."""
    initial=soc if soc is not None else settings.minimum_soc
    net=np.asfortranarray(periods['load']-periods['solar'])
    load=periods['load'].mean(axis=0)
    solar=periods['solar'].mean(axis=0)
    hours=np.array([r['hours'] for r in rows])
    charging=[any(inside(pd.Timestamp(r['time']).tz_convert(settings.timezone),w.start,w.end)
                  for w in settings.charging_windows) for r in rows]
    next_charge=next((i for i,on in enumerate(charging) if on and (not i or not charging[i-1])),None)
    periods_export=export_periods(settings,rows)
    peak=periods_export[0] if periods_export else [];cutoff=None
    if peak:
        last=peak[-1]
        cutoff=pd.Timestamp(rows[last]['time'])+pd.Timedelta(hours=rows[last]['hours'])
    confidence={k:v['confidence'] for k,v in SCENARIOS.items()}
    available={k:0. for k in confidence}
    schedules={};probabilities={}
    values=dict(available)
    reserve_soc=min(100,settings.minimum_soc+100*settings.reserve_kwh/settings.battery_capacity_kwh)
    projections={}
    for plan in ('none',*confidence):
        selected_schedule=schedules.get(plan,{})
        amount=values.get(plan,0.)
        requested=sum(selected_schedule.values())
        states,outside,delivered,flows=simulate_paths(settings,rows,net,initial,eta_c,eta_d,usage,
            export_schedule=selected_schedule,record_flows=True,standby_kw=standby_kw)
        unallowed=(outside*hours).sum(axis=1)
        delivered_ok=delivered>=requested-DELIVERY_TOLERANCE_KWH
        success=float((acceptable(settings,rows,states,outside)&delivered_ok).mean())
        if plan=='none':
            imports=float(unallowed.mean())
            baseline=success
            check=recovery_check(settings,rows,states,outside)
            if trusted:
                stored,_=allowances(settings,rows,net,initial,eta_c,eta_d,usage,None,standby_kw=standby_kw,check=check)
                available={k:confident_amount(stored,c) for k,c in confidence.items()}
                schedules,probabilities=plan_exports(settings,rows,net,initial,eta_c,eta_d,usage,confidence,standby_kw)
                if peak:values.update({k:v[peak[0]] for k,v in schedules.items()})
        export_success=float((check(states,outside)&delivered_ok).mean()) if requested else None
        window_rates=probabilities.get(plan,{})
        target=confidence.get(plan,confidence['low'])
        expected_charge=None
        if next_charge is not None:
            expected_charge=float(states[:,next_charge-1].mean()) if next_charge else initial
        window_export=(flows['battery_export_kw'][:,peak]*hours[peak]).sum(axis=1)
        outcomes={
            'window_delivery_probability':float((window_export>=amount-DELIVERY_TOLERANCE_KWH).mean()) if amount else None,
            'reserve_breach_probability':float((states.min(axis=1)+RESERVE_TOLERANCE_SOC<reserve_soc).mean()),
            'minimum_soc_probability':float(((states.min(axis=1)<=settings.minimum_soc+RESERVE_TOLERANCE_SOC)
                                             | (initial<=settings.minimum_soc)).mean()),
            'unexpected_import_probability':float((unallowed>IMPORT_TOLERANCE_KWH).mean()),
            'export_delivery_probability':float(delivered_ok.mean()) if requested else None,
            'schedule_success_probability':success,
            'export_success_probability':export_success,
            'next_charging_window':rows[next_charge]['time'] if next_charge is not None else None,
            'expected_soc_at_next_charge':expected_charge,
        } if trusted else None
        lower,median,upper=np.percentile(states,[10,50,90],axis=0)
        means={k:flows[k].mean(axis=0) for k in ('requested_discharge_kw','battery_discharge_kw','grid_import_kw','battery_export_kw')}
        del flows
        projection=[]
        for i,r in enumerate(rows):
            projection.append({'time':r['time'],'hours':r['hours'],'peak_window':r['peak_window'],
                               'charging_window':charging[i],
                               'soc_point':float(median[i]) if soc is not None else None,
                               'soc_scenario_low':float(lower[i]) if soc is not None else None,
                               'soc_scenario_high':float(upper[i]) if soc is not None else None,
                               'load_scenario_kw':float(load[i]),'solar_scenario_kw':float(solar[i]),
                               **{k:float(v[i]) for k,v in means.items()}})
        projections[plan]={'requested_export_kwh':amount,'modeled_export_kwh':round(float(window_export.mean()),3),
                           'total_modeled_export_kwh':round(float(delivered.mean()),3),
                           'total_requested_export_kwh':round(requested,3),
                           'export_windows':[{'start':rows[period[0]]['time'],
                                              'end':(pd.Timestamp(rows[period[-1]]['time'])+pd.Timedelta(hours=rows[period[-1]]['hours'])).isoformat(),
                                              'requested_export_kwh':selected_schedule.get(period[0],0.),
                                              'success_probability':window_rates.get(period[0]),
                                              'discharge_rate_kw':export_rate(pd.Timestamp(rows[period[0]]['time']).tz_convert(settings.timezone),settings)} for period in periods_export],
                           'discharge_rate_kw':export_rate(pd.Timestamp(rows[peak[0]]['time']).tz_convert(settings.timezone),settings) if peak else 0.,'scenario':SCENARIOS.get(plan,{'name':'No export','confidence':None}),
                           'outcomes':outcomes,
                           'baseline_feasible':baseline>=target if trusted else None,
                           'scenario_feasible':all(v is None or v>=target for v in window_rates.values()) if trusted and requested else None,
                           'unallowed_import_kwh':round(float(unallowed.mean()),3),
                           'flow_basis':'Mean power and median charge across complete sampled paths under this schedule',
                           'policy':POLICY,'forecast':projection}
    return available,values,projections,imports,peak,cutoff


def chart_history(settings,now):
    """Stable completed-hour power, a provisional endpoint, and five-minute battery."""
    start=now-pd.Timedelta(hours=24)
    sensors={'load_actual':settings.consumption_entity,'solar_actual':settings.solar_ct_entity}
    ha=HomeAssistant(settings,timeout=15)
    power=ha.frame(list(dict.fromkeys(sensors.values())),start.floor('h'),now,period='hour')
    frame=ha.frame([settings.battery_soc_entity],start,now,period='5minute')
    rows={}
    for t,values in frame.iterrows():
        time=max(start,t+pd.Timedelta(minutes=2.5))
        if time>=now:continue
        rows[time]={'time':time.isoformat(),'soc_actual':float(values[settings.battery_soc_entity]) if pd.notna(values[settings.battery_soc_entity]) else None}
    completed=power.loc[power.index+pd.Timedelta(hours=1)<=now]
    last=completed.index[-1]
    partial=now.floor('h') if now>now.floor('h') else None
    # Exact hourly anchors prevent sampling from rounding off the final solid point.
    for time in [*completed.index,now] if partial is not None else completed.index:
        if start<=time<=now:
            rows.setdefault(time,{'time':time.isoformat(),'soc_actual':None,'power_only':True})
    for time,row in sorted(rows.items()):
        hour=time.floor('h');next_hour=hour+pd.Timedelta(hours=1)
        weight=(time-hour)/pd.Timedelta(hours=1)
        for key,entity in sensors.items():
            a=completed.at[hour,entity] if hour in completed.index else np.nan
            b=completed.at[next_hour,entity] if next_hour in completed.index else a if time==last else np.nan
            row[key]=float(a+(b-a)*weight) if time<=last and pd.notna(a) and pd.notna(b) else None
            a=completed.at[last,entity]
            b=power.at[partial,entity] if partial is not None and partial in power.index else np.nan
            provisional=key.replace('_actual','_provisional')
            row[provisional]=float(a+(b-a)*((time-last)/(now-last))) if time>=last and pd.notna(a) and pd.notna(b) else None
        if partial is not None and time>last:row['power_cutoff']=now.isoformat()
    rows=[row for _,row in sorted(rows.items())]
    # Open-Meteo's recent-past coverage is model-based, not an on-site observation.
    try:
        weather=consumption_weather(settings,start.floor('h'),now.ceil('h'))['temperature_2m']
        times=pd.DatetimeIndex([pd.Timestamp(r['time']) for r in rows])
        temperatures=weather.reindex(weather.index.union(times)).sort_index().interpolate(method='time',limit_area='inside').reindex(times)
    except Exception:
        temperatures=pd.Series(float('nan'),index=range(len(rows)))
    for row,value in zip(rows,temperatures):row['temperature_actual']=float(value) if pd.notna(value) else None

    return rows


class Forecaster:
    def __init__(self):
        self.load_cache=None; self.solar_cache=None; self.load_at=0; self.solar_at=0
        self.history_cache=[];self.history_at=0

    def run(self,settings,live,force=False):
        now=pd.Timestamp.now(tz='UTC'); end=forecast_end(settings,now)
        hours=pd.date_range(now.floor('h'),end.ceil('h'),freq='1h')
        warnings=[]; ready_load=model_ready(settings,'load','load'); ready_solar=all(model_ready(settings,'solar-'+b.id,'solar',b.id) for b in solar_banks(settings))
        eta_meta=read_json('model-battery',{})
        battery_ready=model_ready(settings,'battery','battery')
        if not ready_load: warnings.append('Consumption LightGBM needs calibration for the current configuration.')
        if not ready_solar: warnings.append('Solar production model needs calibration for the current configuration.')
        if not battery_ready: warnings.append('Battery efficiencies need measured calibration.')
        elapsed=now.timestamp()
        def refresh_due(cache, updated_at, interval_minutes):
            if force or cache is None or cache.index.max()<hours[-1]:
                return True
            if cache.attrs.get('cached_weather'):
                interval_minutes=min(interval_minutes,5)
            fetched_at=cache.attrs.get('fetched_at')
            return (elapsed-updated_at>=interval_minutes*60 or
                    (fetched_at and now>=pd.Timestamp(fetched_at)+LIVE_WEATHER_MAX_AGE))

        need_load=refresh_due(self.load_cache,self.load_at,settings.load_interval_minutes)
        need_solar=refresh_due(self.solar_cache,self.solar_at,settings.solar_interval_minutes)
        cache_hours=pd.date_range(hours[0],periods=73,freq='h')
        if need_load:
            weather_available=True
            try:
                weather=consumption_weather(settings,cache_hours[0]-pd.Timedelta(hours=24),cache_hours[-1]+pd.Timedelta(hours=1))
            except Exception as exc:
                weather_available=False
                warnings.append(f'Chosen weather model unavailable: {exc}')
                if ready_load:raise ValueError('Selected weather unavailable for consumption forecast') from exc
                weather=pd.DataFrame({'temperature_2m':20.,'shortwave_radiation':0.},index=cache_hours)
            calendar=Calendar(settings).load();f=features(weather.reindex(cache_hours),settings,calendar)
            if calendar.summary(hours)['missing_school_hours']:warnings.append('School calendar does not cover the forecast period.')
            history_start=hours[0]-pd.Timedelta(days=58)
            policy=active_policy(settings,'load');history_entities=policy['entities'] or settings.historical_consumption_entities
            recent=HomeAssistant(settings,timeout=20).frame(history_entities,history_start,hours[0],measurement_kind='load',max_power_kw=policy['max_power_kw'],units=policy['units'],corrections=policy['corrections'])
            observed=splice(recent,history_entities,policy['combine']) if not recent.empty else pd.Series(dtype=float,index=pd.DatetimeIndex([],tz='UTC'))
            context,quality=quality_frame(observed,settings,'load',policy['max_power_kw'],corrections=policy['corrections'],minmax=target_bounds(recent,history_entities))
            metadata=load_context_metadata(recent,history_entities,settings,quality,policy['combine'],policy['max_power_kw'])
            context['temperature_2m']=weather.temperature_2m.reindex(context.index)
            context.attrs={};f.attrs={}
            f=pd.concat([context,f]).sort_index();attach_load_context(f,metadata)
            profile=read_json('model-load',{}).get('hour_profile',{})
            if ready_load:
                artifact=joblib.load(DATA/'load.joblib');predictor=LoadPredictor(artifact)
                from .load_training import feature_rows
                x=feature_rows(f,hours[0],cache_hours,settings.timezone,legacy=artifact.get('pipeline')=='lightgbm-quantile-direct-v2')
                run=weather.attrs.get('run');x['weather_run_age']=(hours[0]-pd.Timestamp(run)).total_seconds()/3600 if run else np.nan
                q=predictor.predict(x)
                model_id=read_json('model-load',{}).get('trained_at','legacy')
                q['base_point']=q['point'].copy()
                q['point']=np.maximum(0,q['point']+recent_correction(settled_records('load',hours[0],model_identity=model_id),hours[0],x.lead_hours,artifact.get('correction')))
                record_issue('load',hours[0],cache_hours,x,q,weather,model_id,issued_at=now.isoformat())
                values={f'load_{k}':q[k] for k in ('low','middle','high','point')}
            else:
                base=np.array([float(profile.get(str(t.tz_convert(settings.timezone).hour),1.)) for t in cache_hours])
                values={f'load_{k}':base for k in ('low','middle','high','point')}
                warnings.append('Generic hourly consumption profile is display-only; allowances require calibration.')
            values['temperature_c']=weather['temperature_2m'].reindex(cache_hours).astype(object).where(lambda x:x.notna(),None).to_numpy() if weather_available else [None]*len(cache_hours)
            self.load_cache=pd.DataFrame(values,index=cache_hours);self.load_at=elapsed
            self.load_cache.attrs={k:weather.attrs[k] for k in ('fetched_at','cached_weather') if k in weather.attrs}
        if need_solar:
            total=pd.DataFrame(0.,index=cache_hours,columns=['solar_low','solar_middle','solar_high','solar_point',*[f'solar_{k}_{b.id}' for b in solar_banks(settings) for k in ('low','middle','high','point')]])
            weather_times=[];cached_weather=False
            for bank in solar_banks(settings):
                name='solar-'+bank.id
                if model_ready(settings,name,'solar',bank.id):
                    from .solar_training import solar_predict as bank_quantiles
                    solar=solar_weather(settings,bank,cache_hours[0],cache_hours[-1]+pd.Timedelta(hours=1))
                    weather_times.append(solar.attrs['fetched_at'])
                    cached_weather=cached_weather or solar.attrs.get('cached_weather',False)
                    x=bank_features(solar.reindex(cache_hours),bank,settings,hours[0])
                    if x.drop(columns=['weather_run_age','lead_hours']).isna().any().any(): raise ValueError(f'Incomplete Open-Meteo solar forecast for {bank.name}')
                    model_id=read_json('model-'+name,{}).get('trained_at','legacy')
                    pred=bank_quantiles(joblib.load(DATA/(name+'.joblib')),x,settled_records(name,hours[0],model_identity=model_id),hours[0])
                    record_issue(name,hours[0],cache_hours,x,pred,solar,model_id,issued_at=now.isoformat())
                else: pred={k:np.zeros(len(cache_hours)) for k in ('low','middle','high','point')}
                for k in ('low','middle','high','point'):
                    total[f'solar_{k}_{bank.id}']=pred[k];total['solar_'+k]+=pred[k]
            if weather_times:total.attrs.update(fetched_at=min(weather_times),cached_weather=cached_weather)
            self.solar_cache=total; self.solar_at=elapsed
        # Fifteen minute dispatch plus a partial first/final step. Preserve exact horizon duration.
        boundaries=[now]+list(pd.date_range(now.ceil('15min'),end,freq='15min'))+[end]
        first_day=now.tz_convert(settings.timezone).normalize()-pd.DateOffset(days=1)
        protected_until=end
        clocks={'00:00','06:00','18:00',*[clock for w in settings.export_windows for clock in (w.start,w.end)],*[clock for w in settings.charging_windows for clock in (w.start,w.end)]}
        for day in pd.date_range(first_day,end.tz_convert(settings.timezone).normalize()+pd.DateOffset(days=1),freq='D'):
            for clock in clocks:
                boundary=pd.Timestamp(f'{day.date()} {clock}').tz_localize(settings.timezone,ambiguous=False,nonexistent='shift_forward').tz_convert('UTC')
                if now<boundary<end:boundaries.append(boundary)
        boundaries=sorted(set(boundaries)); rows=[]
        for a,b in zip(boundaries,boundaries[1:]):
            t=a.floor('h')
            row={'time':a.isoformat(),'hours':(b-a).total_seconds()/3600,'peak_window':export_active(a.tz_convert(settings.timezone),settings),**self.load_cache.loc[t].to_dict(),**self.solar_cache.loc[t].to_dict()}
            row['charging_window']=any(inside(a.tz_convert(settings.timezone),w.start,w.end) for w in settings.charging_windows)
            row['net_demand_kw']=row['load_point']-row['solar_point'];row['net_demand_low']=row['load_low']-row['solar_high'];row['net_demand_high']=row['load_high']-row['solar_low'];rows.append(row)
        soc=live.get('soc'); age=snapshot_age(live,now)
        trusted=bool(ready_load and ready_solar and battery_ready and soc is not None and age<SOC_MAX_AGE.total_seconds())
        if soc is not None and soc<settings.minimum_soc:warnings.append('Reported battery SoC is below the operating minimum; the projection retains the reported state.')
        if settings.mc_samples<500:warnings.append('Small Monte Carlo sample count: percentile and risk estimates may be unstable.')
        if soc is None: warnings.append('Battery SoC is unavailable or invalid in Home Assistant; export allowance is zero.')
        elif age>=SOC_MAX_AGE.total_seconds(): warnings.append('No successful Home Assistant snapshot within 15 minutes; export allowance is zero.')
        weather_inputs=[self.load_cache.attrs,self.solar_cache.attrs]
        weather_times=[pd.Timestamp(source['fetched_at']) for source in weather_inputs if 'fetched_at' in source]
        weather_data_at=min(weather_times) if weather_times else None
        cached_weather=any(source.get('cached_weather') for source in weather_inputs)
        if cached_weather:warnings.append('Open-Meteo is temporarily unavailable. The forecast uses recent cached weather.')
        missing=[name for name in ('load_kw','solar_kw','battery_kw') if live.get(name) is None]
        if missing:warnings.append('Live HA readings unavailable: '+', '.join(missing)+'. Historical forecasts remain in use.')
        standby_kw=eta_meta.get('standby_kw',0.) if battery_ready else 0.
        eta_c=eta_meta.get('charge_efficiency',.9) if battery_ready else .9; eta_d=eta_meta.get('discharge_efficiency',.9) if battery_ready else .9
        usage=allowance_used(settings,now)
        periods,history=energy_scenarios(settings,rows,now)
        trusted=trusted and bool(periods['periods'])
        history['status']='Forecast available; coverage not established' if trusted else 'Awaiting calibrated models and current SoC'
        mapping={'low':10,'middle':50,'high':90}
        available,values,projections,imports,peak_indices,cutoff=project(settings,rows,soc,eta_c,eta_d,usage,trusted,periods,standby_kw=standby_kw)
        if force or elapsed-self.history_at>=300:
            try:
                self.history_cache=chart_history(settings,now);self.history_at=elapsed
            except Exception:
                warnings.append('Recorded chart history is temporarily unavailable.')
        actual_history=[r for r in self.history_cache if now-pd.Timedelta(hours=24)<=pd.Timestamp(r['time'])<=now]
        chart=[{**row,**projections['low']['forecast'][i]} for i,row in enumerate(rows)]
        valid_until=now+pd.Timedelta(minutes=max(15,settings.battery_interval_minutes*3))
        if trusted:
            valid_until=min(valid_until,pd.Timestamp(live['updated_at'])+SOC_MAX_AGE)
        if weather_data_at is not None:
            valid_until=min(valid_until,weather_data_at+LIVE_WEATHER_MAX_AGE)
        result={'updated_at':now.isoformat(),'valid_until':valid_until.isoformat(),
                'weather_cached':cached_weather,'weather_data_at':weather_data_at.isoformat() if weather_data_at is not None else None,
                'ready':trusted,'peak_active':export_active(now.tz_convert(settings.timezone),settings),
                'percentiles':mapping,'percentile_basis':'Allowance percentiles correspond to 90%, 50% and 10% target success rates','horizon_hours':round((end-now).total_seconds()/3600,2),'scenarios':SCENARIOS,'energy_period_forecast':periods['periods'],'energy_period_basis':periods['basis'],'excess_kwh':available,'achievable_export_kwh':values,
                'excess_percent':{k:round(v/settings.battery_capacity_kwh*100,2) for k,v in available.items()},
                'achievable_export_percent':{k:round(v/eta_d/settings.battery_capacity_kwh*100,2) for k,v in values.items()},
                'forecast':chart,'soc_projections':projections,'actual_history':actual_history,
                'export_policy':{'name':POLICY,'schedule':'Each window has its own success target and carries forward the simulated charge and grid use from earlier windows','discharge_rate_kw':projections['middle']['discharge_rate_kw'],
                    'safety_horizon_hours':round((end-now).total_seconds()/3600,2),'safety_end':end.isoformat(),'horizon_basis':'Safety checks use the complete configured forecast period',
                    'reserve_rule':'Keep reserve or match the no-export charge before and during an existing shortfall',
                    'import_rule':'No additional imports beyond the configured allowances compared with no export',
                    'import_tolerance_kwh':IMPORT_TOLERANCE_KWH,'reserve_tolerance_soc':RESERVE_TOLERANCE_SOC,'delivery_tolerance_kwh':DELIVERY_TOLERANCE_KWH,
                    'execution':'Advisory only; external controllers must execute this schedule to share its assumptions'},
                'planned_export_window':{'start':rows[peak_indices[0]]['time'],'end':cutoff.isoformat(),'discharge_rate_kw':projections['middle']['discharge_rate_kw']} if peak_indices else None,
                'warnings':warnings,'live':live,'outside_window_import_kwh':round(imports,3),
                'model_updated_at':{'load':pd.Timestamp(self.load_at,unit='s',tz='UTC').isoformat(),'solar':pd.Timestamp(self.solar_at,unit='s',tz='UTC').isoformat()},
                'uncertainty':history,'load_point_method':read_json('model-load',{}).get('point_method',{'head':'middle','baseline_weight':0}),'load_forecast_basis':LOAD_PIPELINE,'soc_band_method':POLICY,'weather_model':settings.weather_model,'quality_policy':QUALITY_POLICY,'source_policy':active_policy(settings,'load'),
                'calibration':{'charge_efficiency':eta_c,'discharge_efficiency':eta_d,'standby_kw':standby_kw},
                'used_window_allowance_kwh':usage,
                'energy_metric_basis':{'excess_kwh':'Stored battery energy above forecast household needs and configured minimum/reserve; not capped by export power or peak time',
                                       'achievable_export_kwh':'AC energy deliverable to the grid in the current/upcoming peak; limited by excess, discharge losses, inverter power and remaining time'},
                'note':'Window success compares adding that export to the earlier schedule. Export success covers all windows without creating or worsening a shortfall. Schedule success counts all shortfalls, including those present with no export. Shading shows pointwise P10–P90 charge. Simulated probabilities have not been validated against battery outcomes.'}

        return result
