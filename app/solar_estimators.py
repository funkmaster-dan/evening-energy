"""Small solar point alternatives with one shared learned physical scale."""
import os
import numpy as np
from lightgbm import LGBMRegressor


class SolarEnergyModel:
    def __init__(self,family='physical'):
        self.family=family

    @staticmethod
    def irradiance(x):
        # Temperature remains an input to the residual learner; no panel wattage is assumed.
        return np.maximum(0,x['tilted_irradiance'].to_numpy(float))/1000

    def fit(self,x,y,sample_weight=None):
        self.feature_name_=list(x.columns)
        w=np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight,float)
        sunlight=self.irradiance(x);denominator=np.sum(w*sunlight**2)
        self.scale_=max(0,float(np.sum(w*sunlight*y)/denominator)) if denominator>0 else 0.
        self.residual_=None;self.iterations_=0
        if self.family=='residual':
            self.residual_=LGBMRegressor(objective='regression',n_estimators=120,num_leaves=7,max_depth=3,min_child_samples=50,learning_rate=.03,reg_lambda=10.,reg_alpha=1.,verbosity=-1,n_jobs=max(1,int(os.getenv('ENERGY_TRAIN_THREADS','2'))),random_state=42,deterministic=True,force_col_wise=True)
            self.residual_.fit(x,np.asarray(y)-sunlight*self.scale_,sample_weight=w)
            self.iterations_=120
        self.feature_importances_=self.residual_.feature_importances_ if self.residual_ is not None else np.array([int(c=='tilted_irradiance') for c in x.columns])
        return self

    def predict(self,x):
        prediction=self.irradiance(x)*self.scale_
        if self.residual_ is not None:prediction+=self.residual_.predict(x.reindex(columns=self.feature_name_))
        return np.maximum(0,prediction)


def compare_points(settings,x,y,times,methods,train_end,development,dev_predictions,
                   cases,predictions,baseline,baseline_energy,point_method):
    """Replay alternative point forecasts without changing quantiles or saving candidates."""
    import pandas as pd
    from .forecast_policy import calibrated_point,fit_calibration
    from .study import fitting_weights,normalized,paired_bootstrap,summarize

    def replay(model,issues,original,calibration=None):
        forecasts=[]
        for case,q in zip(issues,original):
            features=case['x']
            point=model.predict(features.reindex(columns=x.columns))
            point=calibrated_point(point,features.lead_hours,calibration)
            point[~case['daylight']]=0
            forecasts.append({**q,'point':point})
        return summarize(issues,forecasts,settings,'solar')

    def metrics(result):
        return {key:result[key] for key in ('daytime','daily','horizons')}

    report={'validation_start':str(cases[0]['origin']),'validation_end':str(cases[-1]['end']),
            'issue_days':baseline['distinct_issue_days'],'lightgbm':{**metrics(baseline),'point_method':point_method}}
    cutoff=development['start']
    early=times+pd.Timedelta(hours=1)<=cutoff
    for family in ('physical','residual'):
        # Estimate the scale and residuals again at each cutoff, before seeing its targets.
        probe=SolarEnergyModel(family).fit(x.loc[early],y[early],fitting_weights(times[early],methods[early],cutoff))
        _,_,records=replay(probe,development['cases'],dev_predictions)
        calibration=fit_calibration(records,grouped=True,solar=True)
        model=SolarEnergyModel(family).fit(x,y,fitting_weights(times,methods,train_end))
        result,energy,_=replay(model,cases,predictions,calibration)
        report[family]={**metrics(result),'scale_kw':model.scale_,
                        'relative_to_lightgbm':normalized(result,baseline,'solar'),
                        'paired_vs_lightgbm':{h:paired_bootstrap(energy[h],baseline_energy[h]) for h in ('daily','24','48','72')}}
    return report
