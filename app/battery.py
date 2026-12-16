"""Shared battery equations for point forecasts and Monte Carlo paths."""
from datetime import datetime,timedelta
import numpy as np, pandas as pd


def inside(t,start,end):
    a=datetime.strptime(start,'%H:%M').time();b=datetime.strptime(end,'%H:%M').time();v=t.time().replace(tzinfo=None)
    return a<=v<b if a<b else v>=a or v<b


def export_active(t,settings):
    return any(inside(t,w.start,w.end) for w in settings.export_windows)


def export_rate(t,settings):
    window=next((w for w in settings.export_windows if inside(t,w.start,w.end)),None)
    if window is None:return 0.
    return min(settings.battery_discharge_limit_kw,window.discharge_kw if window.discharge_kw is not None else settings.battery_discharge_limit_kw)


def window_day(t,w):
    if w.start>w.end and t.strftime('%H:%M')<w.end:return (t-timedelta(days=1)).date().isoformat()
    return t.date().isoformat()


# Shared acceptance tolerances, also exposed with the advisory schedule.
IMPORT_TOLERANCE_KWH=.01
RESERVE_TOLERANCE_SOC=.001
DELIVERY_TOLERANCE_KWH=.001
POLICY='import-risk-v1'


def export_mask(settings,rows,cutoff=None):
    """Every configured export interval before an optional cutoff."""
    return np.array([export_active(pd.Timestamp(r['time']).tz_convert(settings.timezone),settings)
                     and (cutoff is None or pd.Timestamp(r['time'])<cutoff) for r in rows])


def export_periods(settings,rows):
    """Separate each daily window occurrence, including overnight windows."""
    periods=[];previous=None
    for i,row in enumerate(rows):
        t=pd.Timestamp(row['time']).tz_convert(settings.timezone)
        key=next(((j,window_day(t,w)) for j,w in enumerate(settings.export_windows) if inside(t,w.start,w.end)),None)
        if key is not None:
            if key!=previous:periods.append([])
            periods[-1].append(i)
        previous=key
    return periods


def acceptable(settings,rows,candidate,outside):
    weights=np.asarray([r['hours'] for r in rows])
    unallowed=(outside*weights).sum(axis=1)
    reserve_soc=min(100,settings.minimum_soc+100*settings.reserve_kwh/settings.battery_capacity_kwh)
    reserve_ok=(candidate+RESERVE_TOLERANCE_SOC>=reserve_soc).all(axis=1)
    return (unallowed<=IMPORT_TOLERANCE_KWH)&reserve_ok


def simulate_paths(settings,rows,net,initial_soc,eta_c,eta_d,used_allowance=None,
                   export_kwh=0.,export_cutoff=None,record_flows=False,export_schedule=None,standby_kw=0.):
    """Advance one or many paths; optionally retain detailed display flows."""
    net=np.asarray(net,float);n,steps=net.shape
    capacity=settings.battery_capacity_kwh;minimum=capacity*settings.minimum_soc/100
    energy=np.broadcast_to(np.asarray(initial_soc,float),(n,)).copy()*capacity/100
    reserve=minimum+settings.reserve_kwh
    eligible=export_mask(settings,rows,export_cutoff)
    scheduled_starts={period[0] for period in export_periods(settings,rows)} if export_schedule is not None else set()
    remaining=np.broadcast_to(np.asarray(export_kwh,float),(n,)).copy();delivered=np.zeros(n)
    usage={k:np.full(n,v,float) for k,v in (used_allowance or {}).items()}
    soc=np.empty((n,steps),order='F');outside=np.empty_like(soc)
    flows={key:np.empty_like(soc) for key in ('grid_import_kw','battery_export_kw','power_limited_import_kw','energy_shortfall_import_kw','charge_kw','discharge_kw','household_import_kw','grid_charge_kw','requested_discharge_kw','battery_discharge_kw')} if record_flows else None
    if record_flows:flows['outside_window_import_kw']=outside
    for i,row in enumerate(rows):
        t=pd.Timestamp(row['time']).tz_convert(settings.timezone);dt=row['hours']
        energy=np.maximum(0,energy-standby_kw*dt)
        if i in scheduled_starts:
            remaining=np.broadcast_to(np.asarray(export_schedule.get(i,0.),float),(n,)).copy()
        window=next(((j,w) for j,w in enumerate(settings.charging_windows) if inside(t,w.start,w.end)),None)
        surplus=np.maximum(0,-net[:,i]);demand=np.maximum(0,net[:,i])
        charge=np.where(net[:,i]<=0,np.minimum(np.minimum(surplus,settings.battery_charge_limit_kw),(capacity-energy)/(eta_c*dt)),0.)
        energy+=charge*eta_c*dt
        imported=np.zeros(n)
        if window:
            j,w=window;key=f'{j}:{window_day(t,w)}'
            used=usage.setdefault(key,np.zeros(n))
            available=np.maximum(0,w.limit_kwh-used)/dt
            imported=np.minimum(demand,available);used+=imported*dt;demand-=imported
        discharge=np.minimum(np.minimum(demand,settings.battery_discharge_limit_kw),np.maximum(0,energy-minimum)*eta_d/dt)
        energy-=discharge*dt/eta_d;outside[:,i]=np.maximum(0,demand-discharge)
        imported+=outside[:,i]
        if record_flows:
            power_import=np.maximum(0,demand-settings.battery_discharge_limit_kw)
            flows['power_limited_import_kw'][:,i]=power_import
            flows['energy_shortfall_import_kw'][:,i]=np.maximum(0,outside[:,i]-power_import)
        household_import=imported.copy();grid_charge=np.zeros(n)
        if window:
            available=np.maximum(0,w.limit_kwh-used)/dt
            grid_charge=np.minimum(np.minimum(settings.battery_charge_limit_kw if w.charge_kw is None else w.charge_kw,np.maximum(0,settings.battery_charge_limit_kw-charge)),np.minimum(available,np.maximum(0,capacity-energy)/(eta_c*dt)))
            energy+=grid_charge*eta_c*dt;used+=grid_charge*dt
            charge+=grid_charge;imported+=grid_charge
        # Fixed total battery AC discharge while exporting. Home demand takes
        # priority; the remainder reaches the grid. Stop at the energy target.
        rate=export_rate(t,settings)
        active=eligible[i]&(remaining>1e-9)
        amount=np.where(active,np.maximum(0,remaining)/dt,0.)
        extra=np.minimum(np.maximum(0,amount),np.minimum(np.maximum(0,rate-discharge),np.maximum(0,energy-reserve)*eta_d/dt))
        energy-=extra*dt/eta_d;remaining-=extra*dt;delivered+=extra*dt
        soc[:,i]=100*np.maximum(0,energy)/capacity
        if record_flows:
            for key,value in [('grid_import_kw',imported),('battery_export_kw',extra),('charge_kw',charge),('discharge_kw',discharge),('household_import_kw',household_import),('grid_charge_kw',grid_charge),('requested_discharge_kw',np.where(active,rate,0.)),('battery_discharge_kw',discharge+extra)]:flows[key][:,i]=value
    result=(soc,outside,delivered)
    return (*result,flows) if record_flows else result


def path_limits(n,maximum,feasible):
    """Search each path to the 0.01 kWh precision used for allowances."""
    lower=np.zeros(n,dtype=int)
    upper=np.full(n,int(np.floor(maximum*100+1e-8)))
    while np.any(lower<upper):
        cents=(lower+upper+1)//2
        ok=feasible(cents/100)
        lower=np.where(ok,cents,lower)
        upper=np.where(ok,upper,np.maximum(lower,cents-1))
    return lower/100


def recovery_check(settings,rows,baseline,imports):
    """Compare each proposed path with the same household and weather without export."""
    hours=np.array([r['hours'] for r in rows])
    reserve=min(100,settings.minimum_soc+100*settings.reserve_kwh/settings.battery_capacity_kwh)
    shortfall=(baseline+RESERVE_TOLERANCE_SOC<reserve)|(imports>1e-9)
    # Match the no-export charge BEFORE a shortfall and throughout it. Comparing
    # only its end could mistake both paths hitting minimum charge for recovery.
    recover=shortfall.copy()
    recover[:,:-1]|=shortfall[:,1:]
    floor=np.where(recover,baseline,reserve)-RESERVE_TOLERANCE_SOC

    def check(states,outside):
        added_import=(np.maximum(0,outside-imports)*hours).sum(axis=1)
        return (states>=floor).all(axis=1)&(added_import<=IMPORT_TOLERANCE_KWH)
    return check


def allowances(settings,rows,net,soc,eta_c,eta_d,usage,cutoff,include_stored=True,standby_kw=0.,check=None):
    """Shared counterfactual searches for stored excess and achievable export."""
    reserve_soc=min(100,settings.minimum_soc+100*settings.reserve_kwh/settings.battery_capacity_kwh)
    n=len(net)
    if check is None:
        base,imports,_=simulate_paths(settings,rows,net,soc,eta_c,eta_d,usage,standby_kw=standby_kw)
        check=recovery_check(settings,rows,base,imports)
    def can_remove(amount):
        candidate,outside,_=simulate_paths(settings,rows,net,soc-100*amount/settings.battery_capacity_kwh,eta_c,eta_d,usage,standby_kw=standby_kw)
        return check(candidate,outside)

    def can_export(amount):
        candidate,outside,delivered=simulate_paths(settings,rows,net,soc,eta_c,eta_d,usage,amount,cutoff,standby_kw=standby_kw)
        return check(candidate,outside)&(delivered>=amount-DELIVERY_TOLERANCE_KWH)

    maximum=max(0,(soc-reserve_soc)*settings.battery_capacity_kwh/100)
    stored=path_limits(n,maximum,can_remove) if include_stored else np.zeros(n)
    if cutoff is None:return stored,np.zeros(n)
    maximum=sum(r['hours']*export_rate(pd.Timestamp(r['time']).tz_convert(settings.timezone),settings) for r,on in zip(rows,export_mask(settings,rows,cutoff)) if on)
    return stored,path_limits(n,maximum,can_export)


def confident_amount(amounts,confidence):
    """Largest sampled allowance supported by at least confidence of paths."""
    required=int(np.ceil(len(amounts)*confidence))
    return float(np.partition(amounts,-required)[-required])


def additional_imports(outside,baseline,hours):
    """Never offset an extra import with a saving at another time."""
    return np.maximum(0,outside-baseline) @ hours


def plan_exports(settings,rows,net,soc,eta_c,eta_d,usage,baseline,standby_kw=0.):
    """Search complete schedules against a single budget of affected paths.

    Try balanced, earliest-first and latest-first allocations. Refine each
    window while keeping the rest fixed. This is a bounded heuristic.
    """
    periods=export_periods(settings,rows)
    if not periods:return {}
    starts=[p[0] for p in periods]
    hours=np.array([r['hours'] for r in rows])
    caps=np.array([int(100*sum(hours[i]*export_rate(pd.Timestamp(rows[i]['time']).tz_convert(settings.timezone),settings)
                               for i in p)+1e-7) for p in periods])
    budget=int(len(net)*settings.import_risk_percent/100+1e-9)
    zero=np.zeros_like(caps)
    best=zero
    best_score=(0.,0.,0)
    cache={}
    def evaluate(target):
        nonlocal best,best_score
        key=tuple(target)
        if key not in cache:
            _,outside,delivered=simulate_paths(settings,rows,net,soc,eta_c,eta_d,usage,
                export_schedule=dict(zip(starts,target/100)),standby_kw=standby_kw)
            extra=additional_imports(outside,baseline,hours)
            ok=np.count_nonzero(extra>IMPORT_TOLERANCE_KWH)<=budget
            score=(round(float(delivered.mean()),8),-float(extra.mean()),-int(target.sum()))
            if ok and score>best_score:
                best,best_score=target,score
            cache[key]=ok
        return cache[key]

    def expand(origin,limit):
        left,right=0,int(max(limit-origin))
        if not right or evaluate(limit):return limit
        scale=right
        while left+1<right:
            mid=(left+right)//2
            if evaluate(origin+(limit-origin)*mid//scale):left=mid
            else:right=mid
        return origin+(limit-origin)*left//scale

    balanced=expand(zero,caps)
    if len(starts)>1 and np.any(balanced!=caps):
        for target,order in [(balanced,range(len(starts))),(zero,range(len(starts))),(zero,reversed(range(len(starts))))]:
            for i in order:
                limit=target.copy()
                limit[i]=caps[i]
                target=expand(target,limit)
    return dict(zip(starts,(best/100).tolist()))
