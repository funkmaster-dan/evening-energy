"""Chronological solar model selection and independent point calibration."""
import numpy as np
import pandas as pd

HOUR=pd.Timedelta(hours=1)


def solar_periods(frame,start,end,settings,bank,progress,cached_only):
    from .study import cases,origins,window
    # Sample across seasons, with more frequent issues near the fitting cutoff.
    times=frame.index[frame.train_eligible & ~frame.full_dark.astype(bool) &
                      (frame.index>=start) & (frame.index+HOUR<=end)]
    if len(times)<49:raise ValueError('Prepare more daylight history for solar calibration.')
    left=max(times[47]+HOUR,end-pd.Timedelta(days=180))
    issues=[t for t in origins(left,end,settings) if t+24*HOUR<=end]
    if not cached_only:
        earlier=[t for t in issues if t<end-pd.Timedelta(days=35)]
        recent=issues[len(earlier):]
        def sample(group,n):
            return [group[i] for i in np.linspace(0,len(group)-1,min(n,len(group)),dtype=int)]
        issues=sample(earlier,48)+sample(recent,48)
    cc,_=cases(frame,left,end,settings,'solar',bank,progress=progress,cached_only=cached_only,issue_times=issues)
    days=sorted({c['origin'].floor('D') for c in cc})
    if len(days)<3:
        raise ValueError('Prepare solar data again with at least three days of archived training forecasts.')

    def period(lo,hi):
        begin=max(left,days[lo]);stop=days[hi] if hi<len(days) else end.floor('h')
        group=[]
        for c in cc:
            if not begin<=c['origin']<stop:continue
            # No overlapping target hours across a fitting or evaluation boundary.
            cut={**c,'end':stop,'valid':c['valid'] & (c['hours']+HOUR<=stop)}
            if window(cut,24) is not None:group.append(cut)
        return dict(start=begin,end=stop,cases=group,weather_basis='issued')

    n=len(days)
    # Earlier issues seed the first fit. The last two blocks estimate and test offsets.
    first=n//5 if n>=10 else 0
    last=n*3//5 if n>=10 else n//2
    mid=(first+last)//2
    folds=[period(first,mid),period(mid,last)] if last-first>=4 else [period(first,last)]
    folds=[fold for fold in folds if fold['cases']]
    if not folds:
        # A day with only a late issue needs part of the following day.
        last+=1
        folds=[period(0,last)]
    if not folds[0]['cases'] or last>=n:
        raise ValueError('Prepare more complete solar forecast days for model selection.')
    split=(last+n)//2
    calibration=period(last,split)
    check=period(split,n)
    if not calibration['cases'] or not check['cases'] or split-last<3:
        calibration=period(last,n)
        check=None
    if not calibration['cases']:raise ValueError('Prepare more complete solar days for calibration.')
    return {**calibration,'folds':folds,'check':check,'training_issues':cc}


def add_issued_rows(rows,issues,end):
    """Use measured daylight only. A repeated forecast target shares its weight."""
    x,y,times,methods=rows
    chunks=[];targets=[];hours=[]
    for c in issues:
        keep=c['valid'] & c['daylight'] & (c['hours']+HOUR<=end) & c['hours'].isin(times)
        if not keep.any():continue
        chunks.append(c['x'].loc[keep,x.columns])
        targets.append(c['actual'][keep])
        hours.append(c['hours'][keep])
    if not chunks:return rows
    issued=pd.concat(chunks,ignore_index=True).astype(np.float32)
    return (pd.concat([x,issued],ignore_index=True),np.concatenate([y,*targets]),
            times.append(hours),np.concatenate([methods,np.full(len(issued),'issued')]))


def select_strength(calibration,check,models,method,settings):
    from .study import predict
    from .fitting import EnergyValidation
    from .forecast_policy import calibrated_point
    scores=[]
    if calibration and check:
        valid=EnergyValidation(check['cases'],'solar',settings)
        raw=valid.pack([predict(models,c,'solar',method) for c in check['cases']])
        for strength in (0.,.5,1.):
            adjusted=calibrated_point(raw,valid.x.lead_hours,scaled(calibration,strength))
            score,energy,hourly=valid.scores(adjusted)
            scores.append(dict(strength=strength,score=score,energy_mae_per_day=energy,hourly_mae=hourly))
    best=min(scores,key=lambda s:s['score'])['strength'] if scores else 0.
    return scaled(calibration,best),best,scores


def scaled(calibration,strength):
    # The uncertainty interval correction is independent of the point correction.
    return {key:{**offsets,'point':strength*offsets['point']} for key,offsets in calibration.items()}


def select_configuration(rows,development,settings,progress,training_end):
    from .study import BASE,fit_heads
    options={
        'standard':BASE,
        'small':dict(BASE,num_leaves=7,max_depth=3,min_child_samples=50,learning_rate=.03,
                     reg_lambda=10.,reg_alpha=1.,subsample=1.,colsample_bytree=1.),
        'smaller_leaves':dict(BASE,min_child_samples=50),
    }
    results=[]
    for name,params in options.items():
        progress(f'Comparing solar settings ({name})')
        scores=fit_heads(*rows,'solar',development,settings,progress,training_end,base=params,search=True)
        head=min(scores,key=scores.get)
        results.append(dict(configuration=name,score=scores[head],point_method=head,scores=scores))
    winner=min(results,key=lambda r:r['score'])['configuration']
    return winner,options[winner],results


def calibration_models(models,rows,cutoff):
    """Freeze the selected tree counts and refit using only pre-calibration history."""
    from sklearn.base import clone
    from .study import fitting_weights
    x,y,times,methods=rows
    early=times+HOUR<=cutoff
    weights=fitting_weights(times[early],methods[early],cutoff)
    return {key:clone(model).fit(x.loc[early],y[early],sample_weight=weights) for key,model in models.items()}
