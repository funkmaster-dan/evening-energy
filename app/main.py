import asyncio, logging, time, uuid, os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .config import ForecastTraining, Settings, load_settings, read_json, write_json, solar_banks
from .sources import HomeAssistant, store_live
from .ha_inputs import numeric_value, state_available, snapshot_age
from .quality import physical, LOAD_PIPELINE, QUALITY_POLICY, active_policy
from .setup import forecast_training_window, inspect_setup
from .datasets import build_dataset, list_datasets
from .models import train, list_models, list_candidates, promote_candidate, delete_candidate, clean_model_storage
from .forecast import Forecaster, SOC_MAX_AGE
from . import battery_outcomes
from .battery import POLICY, export_active

log=logging.getLogger('energy-tool')
settings=load_settings(); forecaster=Forecaster(); jobs={}; entities=[]; live={}; last_error=None; live_error=None
try:
    forecast=read_json('forecast',{})
    if forecast:pd.Timestamp(forecast['valid_until']).tz_convert('UTC')
except (OSError, TypeError, ValueError, KeyError):
    log.warning('Saved forecast could not be read',exc_info=True)
    forecast={}
if forecast and ('inverter_efficiency' in forecast.get('calibration',{}) or forecast.get('load_forecast_basis')!=LOAD_PIPELINE or forecast.get('quality_policy')!=QUALITY_POLICY or forecast.get('soc_band_method')!=POLICY or forecast.get('export_policy',{}).get('name')!=POLICY):forecast={}
busy=False; forecast_lock=asyncio.Lock()

def refresh_live():
    global entities,live
    current=settings
    states=HomeAssistant(current,timeout=10).states()
    lookup={s['entity_id']:s for s in states}
    banks=solar_banks(current)
    ids={current.consumption_entity,current.solar_ct_entity,current.battery_soc_entity,current.battery_power_entity,*[b.entity for b in banks]}
    now=pd.Timestamp.now(tz='UTC')
    def value(entity,power=False):
        value=numeric_value(lookup.get(entity,{}),power)
        if not power or value is None:return value
        kind='battery_power' if entity==current.battery_power_entity else 'load' if entity==current.consumption_entity else 'solar'
        limit=max(current.battery_charge_limit_kw,current.battery_discharge_limit_kw)*1.2 if kind=='battery_power' else active_policy(current,kind)['max_power_kw']
        bank=next((b for b in banks if b.entity==entity),None)
        if bank:limit=active_policy(current,'solar',bank.id)['max_power_kw']
        cleaned,_=physical(pd.Series([value]),kind,limit)
        return None if pd.isna(cleaned.iloc[0]) else float(cleaned.iloc[0])
    soc=value(current.battery_soc_entity) if lookup.get(current.battery_soc_entity,{}).get('attributes',{}).get('unit_of_measurement')=='%' else None
    if soc is not None and not 0<=soc<=100:soc=None
    inputs={entity:{'available':state_available(lookup.get(entity,{})),'state':lookup.get(entity,{}).get('state'),'last_changed':lookup.get(entity,{}).get('last_changed'),'last_updated':lookup.get(entity,{}).get('last_updated'),'last_reported':lookup.get(entity,{}).get('last_reported')} for entity in ids}
    snapshot={'soc':soc,'load_kw':value(current.consumption_entity,True),'solar_kw':value(current.solar_ct_entity,True),'battery_kw':value(current.battery_power_entity,True),'soc_age_seconds':0,'updated_at':now.isoformat(),'freshness_basis':'Successful Home Assistant snapshot and entity availability; state timestamps show changes, not sensor expiry','inputs':inputs,'banks':[{'name':b.name,'power_kw':value(b.entity,True)} for b in banks]}
    if current is settings and snapshot['updated_at']>live.get('updated_at',''):
        entities,live=states,snapshot
        try:store_live([s for s in states if s['entity_id'] in ids])
        except Exception:log.warning('Could not record live sensor history',exc_info=True)
    return live

async def update_forecast(force=False):
    global forecast,last_error
    async with forecast_lock:
        runner=forecaster; current_settings=settings
        snapshot=live or forecast.get('live',{})
        result=await asyncio.to_thread(runner.run,current_settings,snapshot,force)
        if runner is forecaster:
            forecast=result; last_error=None
            try:write_json('forecast',result)
            except OSError:log.warning('Could not save forecast',exc_info=True)
            try:await asyncio.to_thread(battery_outcomes.update,current_settings,result)
            except Exception:log.warning('Battery outcome tracking failed',exc_info=True)
        return current_forecast()

def invalidate_forecast():
    global forecaster,forecast
    # An in-flight forecast uses its old runner and will discard its result.
    forecaster=Forecaster(); forecast={}
    write_json('forecast',{})

def start_job(label,fn,report_error=True,*,model_results=None):
    global busy
    if busy: raise HTTPException(409,'Another dataset or calibration job is running. Wait for it to finish.')
    busy=True; id=uuid.uuid4().hex[:12]
    jobs[id]={'id':id,'label':label,'status':'running','message':'Starting','started_at':pd.Timestamp.now(tz='UTC').isoformat()}
    if model_results is not None:jobs[id]['model_results']=model_results
    def progress(msg):
        jobs[id]['message']=msg
        log.info('%s: %s',label,msg)
    async def worker():
        global busy,last_error
        try:
            await fn(progress)
            jobs[id].update(status='complete',message='Complete')
            if report_error:last_error=None
        except Exception as exc:
            log.exception('Job failed'); jobs[id].update(status='failed',message=str(exc))
            if report_error:last_error=str(exc)
        finally:
            busy=False; jobs[id]['finished_at']=pd.Timestamp.now(tz='UTC').isoformat(); write_json('jobs',list(jobs.values())[-20:])
    asyncio.create_task(worker()); return jobs[id]

async def poll_live():
    global live_error
    while True:
        current=settings
        try:
            if current.ha_token:
                await asyncio.to_thread(refresh_live)
                live_error=None
        except Exception as exc:
            if live_error is None:log.warning('Home Assistant snapshot failed',exc_info=True)
            live_error=f'Home Assistant snapshot failed: {type(exc).__name__}'
        delay=current.live_interval_seconds if current.ha_token else 5
        if live_error or current is not settings:delay=5
        await asyncio.sleep(delay)

async def scheduler():
    global last_error
    last_runner=None; next_refresh=0
    while True:
        runner=forecaster
        interval=settings.battery_interval_minutes*60
        try:
            if settings.ha_token and (live or snapshot_age(forecast.get('live',{}))<SOC_MAX_AGE.total_seconds() or live_error):
                if runner is not last_runner or time.monotonic()>=next_refresh:
                    last_runner=runner
                    started=time.monotonic()
                    await update_forecast()
                    next_refresh=max(started+interval,time.monotonic()+5)
        except Exception as exc:
            if runner is forecaster:last_error=str(exc)
            log.warning('Refresh: %s',exc,exc_info=True)
            next_refresh=time.monotonic()+min(60,interval)
        await asyncio.sleep(5)

def forecast_training_ids(current):
    return ['load', *('solar-'+bank.id for bank in solar_banks(current))]

def training_status_file(dataset_id):
    return 'battery-auto-training' if dataset_id=='battery' else 'auto-training-'+dataset_id

def auto_training_next(now, status, cadence):
    today=now.normalize()
    due=today
    if last:=status.get('last_run'):
        previous=pd.Timestamp(last).tz_convert(now.tz).normalize()
        offset={'daily':pd.DateOffset(days=1),'weekly':pd.DateOffset(weeks=1),'monthly':pd.DateOffset(months=1)}
        due=previous+offset[cadence]
    if attempted:=status.get('attempted_date'):
        retry=pd.Timestamp(date.fromisoformat(attempted)+timedelta(days=1),tz=now.tz)
        due=max(due,retry)
    return due

def recover_auto_training(dataset_id):
    key=training_status_file(dataset_id)
    status=read_json(key,{})
    if status.get('status')!='running':return
    started=pd.Timestamp(status['started_at'])
    candidate=read_json('candidate-'+dataset_id,{}).get('trained_at')
    # Only this job could have created a candidate after it started.
    if candidate and pd.Timestamp(candidate)>=started:
        delete_candidate(dataset_id)
    active=read_json('model-'+dataset_id,{}).get('trained_at')
    if active and pd.Timestamp(active)>=started:
        invalidate_forecast()
    write_json(key,{**status,'status':'interrupted','message':'Training was interrupted. A retry is pending.',
                    'attempted_date':None,'finished_at':pd.Timestamp.now(tz='UTC').isoformat()})

def automatic_dataset(current, dataset_id, options, now):
    if dataset_id=='battery':
        end_day=now.date()-timedelta(days=1)
        start_day=end_day-timedelta(days=current.battery_auto_train_history_days-1)
        val_start=end_day-timedelta(days=current.battery_auto_train_validation_days-1)
        return {'kind':'battery','train_start':start_day.isoformat(),'train_end':(val_start-timedelta(days=1)).isoformat(),
                'validation_start':val_start.isoformat(),'validation_end':end_day.isoformat(),
                'entities':[current.battery_power_entity,current.battery_soc_entity]}
    if options.mode=='growing' and options.start_date is None:
        raise ValueError('Save a history start date for the growing training window.')
    window=forecast_training_window(current,dataset_id,options,now=now)
    if reason:=window.get('reason'):
        raise ValueError(reason)
    kind,_,bank_id=dataset_id.partition('-')
    request=options.model_dump(include={'entities','combine','max_power_kw','interpolate_hours','unit'},exclude_none=True)
    previous=read_json('dataset-'+dataset_id,{}).get('request',{})
    request['corrections']=previous['corrections'] if 'corrections' in previous else active_policy(current,kind,bank_id or None)['corrections']
    return {**request,**window['dates'],'kind':kind,'bank_id':bank_id or None,'automatic_window':options.mode}

async def run_automatic_training(current, dataset_id, options, now, status, progress):
    key=training_status_file(dataset_id)
    status={**status,'status':'running','message':'Training model.','started_at':now.isoformat(),
            'attempted_date':now.date().isoformat(),'finished_at':None}
    trained=False
    try:
        write_json(key,status)
        progress('Checking recorded sensor history')
        request=await asyncio.to_thread(automatic_dataset,current,dataset_id,options,now)
        progress('Preparing training data')
        prepared=await asyncio.to_thread(build_dataset,current,request,progress)
        if not prepared['sufficient']:
            raise ValueError(prepared['readiness'])
        progress('Training model')
        await asyncio.to_thread(train,current,dataset_id,progress)
        trained=True
        progress('Activating the new model')
        await asyncio.to_thread(promote_candidate,current,dataset_id)
        invalidate_forecast()
        finished=pd.Timestamp.now(tz=current.timezone).isoformat()
        status.update(last_run=finished,status='complete',message='Model updated.',finished_at=finished)
    except Exception as exc:
        status.update(status='failed',message=str(exc),finished_at=pd.Timestamp.now(tz=current.timezone).isoformat())
        if trained and read_json('candidate-'+dataset_id):
            delete_candidate(dataset_id)
        raise
    finally:
        write_json(key,status)

def schedule_automatic_training():
    if busy:return
    current=settings
    now=pd.Timestamp.now(tz=current.timezone)
    schedules={dataset_id:current.forecast_auto_training[dataset_id] for dataset_id in forecast_training_ids(current)
               if dataset_id in current.forecast_auto_training}
    if current.battery_auto_train_enabled:
        schedules={'battery':None,**schedules}
    for dataset_id,options in schedules.items():
        key=training_status_file(dataset_id)
        status=read_json(key,{})
        cadence=options.cadence if options else current.battery_auto_train_cadence
        if now<auto_training_next(now,status,cadence):continue
        message=None
        if not current.ha_token:
            message='Connect to Home Assistant to start training.'
        elif read_json('candidate-'+dataset_id):
            message='Use or delete the pending candidate to resume automatic training.'
        if message:
            if status.get('message')!=message:write_json(key,{**status,'status':'waiting','message':message})
            continue
        name={'battery':'battery efficiency','load':'home consumption'}.get(dataset_id)
        if name is None:
            name=next(bank.name for bank in solar_banks(current) if dataset_id=='solar-'+bank.id)
        start_job('Automatic training · '+name,
                  lambda progress:run_automatic_training(current,dataset_id,options,now,status,progress),report_error=False)
        return

async def automatic_training_scheduler():
    while True:
        try:schedule_automatic_training()
        except Exception:log.exception('Could not schedule automatic training')
        await asyncio.sleep(30)

@asynccontextmanager
async def lifespan(app):
    settings.save()
    clean_model_storage(settings)
    for dataset_id in ['battery','load','solar-__combined',*('solar-'+bank.id for bank in settings.banks)]:
        recover_auto_training(dataset_id)
    tasks=[asyncio.create_task(poll_live()),asyncio.create_task(scheduler()),asyncio.create_task(automatic_training_scheduler())]
    try:yield
    finally:
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)

app=FastAPI(title='ToU Discharge Forecaster',lifespan=lifespan)
app.mount('/static',StaticFiles(directory='app/static'),name='static')

@app.get('/')
def index(): return FileResponse('app/static/index.html')

@app.get('/api/health')
def health(): return {'status':'ok','ha_configured':bool(settings.ha_token),'release_commit':os.getenv('ENERGY_RELEASE_COMMIT','unknown'),'quality_policy':QUALITY_POLICY}

@app.get('/api/config')
def config(): return settings.public()

@app.put('/api/config')
async def save_config(body:dict):
    global settings,forecaster,forecast,live,entities
    if busy: raise HTTPException(409,'Wait for the current job before changing configuration.')
    data={**settings.model_dump(),**{k:v for k,v in body.items() if k not in ('token_configured',)}}
    if not body.get('ha_token'): data['ha_token']=settings.ha_token
    try:
        next_settings=Settings(**data)
        ZoneInfo(next_settings.timezone)
        for dataset_id,options in next_settings.forecast_auto_training.items():
            if options.mode=='growing' and options.start_date is None and options!=settings.forecast_auto_training.get(dataset_id):
                raise ValueError('Choose a history start date for the growing training window.')
        if next_settings.state not in ['ACT','NSW','NT','QLD','SA','TAS','VIC','WA']: raise ValueError('Choose an Australian state or territory')
        if next_settings.weather_model not in ('ecmwf_ifs','gfs_global','icon_global'): raise ValueError('Choose an available global weather model')
        if len({b.id for b in next_settings.banks})!=len(next_settings.banks) or not next_settings.banks: raise ValueError('Panel banks need unique identifiers')
    except Exception as exc: raise HTTPException(400,str(exc))
    if settings==next_settings:return settings.public()
    auto_fields={'battery_auto_train_enabled','battery_auto_train_history_days','battery_auto_train_validation_days','battery_auto_train_cadence','forecast_auto_training'}
    if settings.model_dump(exclude=auto_fields)==next_settings.model_dump(exclude=auto_fields):
        settings=next_settings;settings.save()
        return settings.public()
    next_forecaster=Forecaster()
    if settings.model_dump(exclude={'reserve_kwh','import_risk_percent'})==next_settings.model_dump(exclude={'reserve_kwh','import_risk_percent'}):
        for name in ('load_cache','solar_cache','load_at','solar_at','history_cache','history_at'):
            setattr(next_forecaster,name,getattr(forecaster,name))
    write_json('forecast',{})
    forecast={}
    if (settings.ha_url,settings.ha_token,settings.battery_soc_entity)!=(next_settings.ha_url,next_settings.ha_token,next_settings.battery_soc_entity):
        live={};entities=[]
    settings=next_settings; settings.save(); clean_model_storage(settings); forecaster=next_forecaster
    return settings.public()

@app.post('/api/connect')
async def connect_ha():
    try:
        await asyncio.to_thread(refresh_live)
        return {'connected':True,'entities':len(entities),'live':live}
    except Exception as exc: raise HTTPException(400,str(exc))

@app.get('/api/setup')
async def setup_check():
    try: return await asyncio.to_thread(inspect_setup, settings)
    except Exception as exc: raise HTTPException(400, str(exc))

@app.get('/api/entities')
async def get_entities(context:str='power',search:str=''):
    if context not in ('power','soc','energy'):raise HTTPException(400,'Unsupported entity context; choose power, soc or energy')
    if not entities and settings.ha_token:
        try: await asyncio.to_thread(refresh_live)
        except Exception as exc: raise HTTPException(400,str(exc))
    result=[]
    for s in entities:
        a=s.get('attributes',{}); dc=a.get('device_class'); unit=a.get('unit_of_measurement','')
        if context=='soc': matched=dc=='battery' or unit=='%'
        elif context=='energy': matched=dc in ('power','energy') or unit in ('W','kW','Wh','kWh')
        else: matched=dc=='power' or unit in ('W','kW')
        if matched and s['entity_id'].startswith('sensor.'):
            d={'id':s['entity_id'],'name':a.get('friendly_name',s['entity_id']),'unit':unit,'state':s['state'],'device_class':dc}
            if not search or search.lower() in (d['id']+' '+d['name']).lower(): result.append(d)
    return sorted(result,key=lambda s:s['id'])

def current_forecast():
    saved=forecast
    if not saved:return {}
    result={**saved}
    now=pd.Timestamp.now(tz='UTC')
    snapshot=live or saved.get('live',{})
    status=None
    if now>=pd.Timestamp(saved['valid_until']):
        status='Forecast expired; refresh required'
    elif result['ready'] and (snapshot.get('soc') is None or snapshot_age(snapshot,now)>=SOC_MAX_AGE.total_seconds()):
        status='Waiting for a current Home Assistant battery reading'
    if status:
        result['ready']=False
        result.update(planned_export_kwh=0.,expected_export_kwh=0.,additional_import_probability=None)
        result['warnings']=[*result.get('warnings',[]),status+'. Export allowance is zero.']
        result['uncertainty']={**result.get('uncertainty',{}),'status':status}
    window=result.get('planned_export_window')
    result.update(should_export=False,export_until=None,peak_active=export_active(now.tz_convert(settings.timezone),settings))
    if (result['ready'] and result['peak_active'] and window and result['expected_export_kwh']>0
            and pd.Timestamp(window['start'])<=now<pd.Timestamp(window['end'])
            and result['additional_import_probability']<=settings.import_risk_percent/100):
        # Limit each command to this forecast's energy budget at full power.
        # A new projection uses updated SoC and remaining window time.
        issued=pd.Timestamp(result['updated_at'])
        def headroom(reading):
            stored=(reading['soc']-settings.minimum_soc)*settings.battery_capacity_kwh/100
            return max(0.,stored-settings.reserve_kwh)*result['calibration']['discharge_efficiency']
        power=settings.battery_discharge_limit_kw
        until=min(pd.Timestamp(window['end']),pd.Timestamp(saved['valid_until']),
                  issued+pd.Timedelta(minutes=settings.battery_interval_minutes+1),
                  max(issued,pd.Timestamp(window['start']))+pd.Timedelta(hours=min(result['planned_export_kwh'],headroom(saved['live']))/power),
                  pd.Timestamp(snapshot['updated_at'])+pd.Timedelta(hours=headroom(snapshot)/power))
        result.update(should_export=bool(now<until),export_until=until.isoformat())
    return result

@app.post('/api/training-window/{dataset_id}')
async def training_window(dataset_id: str, options: ForecastTraining):
    current=settings
    if dataset_id not in forecast_training_ids(current):
        raise HTTPException(404,'Model not found')
    try:
        return await asyncio.to_thread(forecast_training_window,current,dataset_id,options)
    except ValueError as exc:
        raise HTTPException(400,str(exc))

def automatic_training_status(dataset_id, now, cadence):
    status=read_json(training_status_file(dataset_id),{'last_run':None,'status':'idle','message':''})
    due=auto_training_next(now,status,cadence)
    return {**status,'next_run':due.isoformat() if due>now and status.get('status')!='running' else None}

@app.get('/api/dashboard')
def dashboard():
    current=settings
    now=pd.Timestamp.now(tz=current.timezone)
    automatic={dataset_id:automatic_training_status(dataset_id,now,current.forecast_auto_training[dataset_id].cadence)
               for dataset_id in forecast_training_ids(current) if dataset_id in current.forecast_auto_training}
    battery=automatic_training_status('battery',now,current.battery_auto_train_cadence) if current.battery_auto_train_enabled else read_json('battery-auto-training',{'last_run':None,'status':'idle','message':''})
    battery={**battery,'enabled':current.battery_auto_train_enabled,'cadence':current.battery_auto_train_cadence,
             'history_days':current.battery_auto_train_history_days,'validation_days':current.battery_auto_train_validation_days,
             'next_run':battery.get('next_run')}
    return {'battery_outcomes':battery_outcomes.report(),'candidates':list_candidates(),'forecast':current_forecast(),'live':{**live,'soc_age_seconds':snapshot_age(live),'ha_snapshot_age_seconds':snapshot_age(live)},'models':list_models(),'datasets':list_datasets(current),'jobs':list(jobs.values())[-20:],'error':last_error or live_error,'busy':busy,'battery_auto_training':battery,'forecast_auto_training':automatic}

@app.get('/api/battery-outcomes')
def get_battery_outcomes(): return battery_outcomes.report()

@app.get('/api/forecast')
def get_forecast(): return current_forecast()

@app.get('/api/excess')
def get_excess():
    current=current_forecast()
    if not current: raise HTTPException(503,'First forecast is being prepared')
    result={k:v for k,v in current.items() if k not in ('forecast','soc_projections','live','calibration','used_window_allowance_kwh')}
    result['peak_active']=export_active(pd.Timestamp.now(tz=settings.timezone),settings)
    return result

@app.post('/api/refresh')
async def refresh():
    try: return await update_forecast(force=True)
    except Exception as exc:
        log.exception('Manual forecast refresh failed')
        raise HTTPException(400,str(exc))

@app.get('/api/datasets')
def datasets(): return list_datasets(settings)

@app.post('/api/datasets')
async def build(body:dict):
    if body.get('kind') not in ('load','solar','battery'):raise HTTPException(400,'Choose consumption, solar production or battery efficiency')
    return start_job('Build '+body['kind']+' dataset',lambda p:asyncio.to_thread(build_dataset,settings,body,p))

@app.get('/api/models')
def models(): return list_models()

def calibration_options(current,dataset_id):
    if dataset_id=='battery':return None
    if dataset_id in current.forecast_auto_training:
        return current.forecast_auto_training[dataset_id]
    previous=read_json('dataset-'+dataset_id,{}).get('request',{})
    if dataset_id=='load':
        sources=current.historical_consumption_entities or [current.consumption_entity]
    else:
        sources=[next(b.entity for b in solar_banks(current) if 'solar-'+b.id==dataset_id)]
    options={key:previous[key] for key in ('combine','max_power_kw','interpolate_hours','unit') if previous.get(key) is not None}
    return ForecastTraining(entities=previous.get('entities') or sources,**options)


@app.post('/api/train-all')
async def calibrate_all():
    current=settings
    if not current.ha_token:raise HTTPException(400,'Connect to Home Assistant before calibrating all models.')
    results={key:'Waiting' for key in [*forecast_training_ids(current),'battery']}

    async def run(progress):
        for dataset_id in results:
            if read_json('candidate-'+dataset_id):
                results[dataset_id]='Skipped · candidate awaiting review'
                continue
            results[dataset_id]='Calibrating'
            try:
                options=calibration_options(current,dataset_id)
                now=pd.Timestamp.now(tz=current.timezone)
                status=read_json(training_status_file(dataset_id),{})
                await run_automatic_training(current,dataset_id,options,now,status,progress)
                results[dataset_id]='Activated'
            except Exception as exc:
                log.exception('Calibration failed for %s',dataset_id)
                results[dataset_id]='Failed · '+str(exc)

    return start_job('Calibrate all models',run,report_error=False,model_results=results)


@app.post('/api/train/{dataset_id}')
async def calibration(dataset_id:str):
    if dataset_id not in {d['id'] for d in list_datasets(settings)}: raise HTTPException(404,'Dataset not found')
    if read_json('candidate-'+dataset_id): raise HTTPException(409,'Promote or delete the existing candidate first.')
    return start_job('Calibrate '+dataset_id,lambda p:asyncio.to_thread(train,settings,dataset_id,p))

@app.post('/api/models/{dataset_id}/promote')
async def promote(dataset_id:str):
    global busy
    if busy: raise HTTPException(409,'Wait for the current job to finish.')
    busy=True
    try:
        try: result=await asyncio.to_thread(promote_candidate,settings,dataset_id)
        except ValueError as exc: raise HTTPException(400,str(exc))
        invalidate_forecast()
    finally:busy=False
    return result

@app.delete('/api/models/{dataset_id}/candidate')
def discard(dataset_id:str):
    if busy: raise HTTPException(409,'Wait for the current job to finish.')
    try: delete_candidate(dataset_id)
    except ValueError as exc: raise HTTPException(404,str(exc))
    return {'deleted':dataset_id}

@app.get('/api/jobs/{job_id}')
def job(job_id:str):
    if job_id not in jobs: raise HTTPException(404,'Job not found')
    return jobs[job_id]

@app.post('/api/battery/apply-observed-limits')
async def apply_limits():
    global settings,forecaster,forecast
    meta=read_json('model-battery',{})
    if not meta: raise HTTPException(400,'Calibrate the battery first')
    write_json('forecast',{})
    forecast={}
    settings=settings.model_copy(update={'battery_charge_limit_kw':max(.1,meta['observed_charge_kw']),'battery_discharge_limit_kw':max(.1,meta['observed_discharge_kw'])})
    settings.save(); forecaster=Forecaster()
    return settings.public()
