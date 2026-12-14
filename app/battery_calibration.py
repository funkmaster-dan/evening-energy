"""Fit energy balance over uninterrupted runs of the same power direction."""
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


def calibrate(settings, data):
    frame = data['frame']
    power = frame[settings.battery_power_entity]
    soc = frame[settings.battery_soc_entity]
    prior = frame.index.to_series().shift()
    continuous = frame.index - prior == pd.Timedelta(minutes=5)
    interior = soc.between(5, 97, inclusive='neither')
    energy = (power + power.shift()) / 24  # trapezoidal kWh over five minutes
    change = soc.diff() * settings.battery_capacity_kwh / 100
    usable = continuous & interior & interior.shift(fill_value=False) & np.isfinite(energy)
    train = usable & (prior >= data['start']) & (frame.index < data['train_end'])
    valid = usable & (prior >= data['val_start']) & (frame.index < data['end'])
    if not valid.any():
        raise ValueError('Need usable battery validation samples.')
    correlation = energy[train].corr(change[train])
    if not np.isfinite(correlation):
        raise ValueError('Need varying battery power and state of charge.')
    sign = 1 if correlation < 0 else -1
    flow = energy * sign
    direction = np.sign(flow.where(train))
    run = direction.ne(direction.shift()).cumsum()
    intervals = pd.DataFrame({'charge': (-flow).clip(lower=0), 'discharge': flow.clip(lower=0),
                              'hours': 1/12, 'change': change})
    # Summing all deltas gives endpoint SoC change, including flat readings.
    sessions = intervals[train].groupby(run[train]).sum()
    charge = sessions.charge > 0
    discharge = sessions.discharge > 0
    counts = [int((direction == k).sum()) for k in (-1, 1)]
    if min(counts) < 10 or train.sum() < 24:
        raise ValueError('Need both charge and discharge history to calibrate efficiency.')

    # Stored change = input * efficiency - output / efficiency - standby * hours.
    # Weight by duration when fitting average power. Constant-rate history
    # cannot distinguish standby from conversion losses.
    x = np.column_stack([sessions.charge, -sessions.discharge, -sessions.hours])
    weight = np.sqrt(sessions.hours.to_numpy())
    independent = np.linalg.matrix_rank(x) == 3
    columns = 3 if independent else 2
    fit = lsq_linear(x[:, :columns] / weight[:, None], sessions.change.to_numpy() / weight,
                     bounds=([.5, 1, 0][:columns], [1, 2, np.inf][:columns]))
    standby = float(fit.x[2]) if independent else 0.
    adjusted = sessions.change + sessions.hours * standby
    raw_charge = adjusted[charge].sum() / sessions.charge.sum()
    raw_discharge = sessions.discharge.sum() / -adjusted[discharge].sum()
    check = 'Check usable capacity and whether battery power is measured on the AC side of the inverter.'
    if not (.5 <= raw_charge <= 1.15 and .5 <= raw_discharge <= 1.15):
        raise ValueError(f'Inconsistent battery energy balance ({raw_charge:.1%} charge, {raw_discharge:.1%} discharge). {check}')
    warnings = []
    if max(raw_charge, raw_discharge) > 1 or fit.x[0] >= .99999 or fit.x[1] <= 1.00001:
        warnings.append('Efficiency reached the physical limit. ' + check)
    if not independent:
        warnings.append('Insufficient power variation to separate standby loss. Using zero.')
    calibration = dict(charge_efficiency=float(fit.x[0]), discharge_efficiency=float(1/fit.x[1]),
                       standby_kw=standby, calibration_warnings=warnings,
                       power_sign=sign, correlation=round(float(correlation), 3),
                       charge_sessions=int(charge.sum()), discharge_sessions=int(discharge.sum()),
                       charge_samples=counts[0], discharge_samples=counts[1],
                       observed_charge_kw=round(float((-power[train]*sign).clip(lower=0).quantile(.995)), 2),
                       observed_discharge_kw=round(float((power[train]*sign).clip(lower=0).quantile(.995)), 2))
    return calibration, energy[valid], change[valid]


def validate(model, energy, actual, capacity):
    flow = energy * model['power_sign']
    predicted = (-flow).clip(lower=0) * model['charge_efficiency'] - flow.clip(lower=0) / model['discharge_efficiency']
    predicted -= model.get('standby_kw', 0.) / 12
    # Missing or excluded intervals break a window. Never bridge gaps.
    errors = (predicted - actual).asfreq('5min')
    windows = {}
    for hours in (6, 12, 24):
        total = errors.rolling(hours * 12).sum().dropna()
        result = {'samples': len(total)}
        if len(total):
            result.update(mae_kwh=round(float(total.abs().mean()), 4),
                          bias_kwh=round(float(total.mean()), 4),
                          mae_soc_pp=round(float(total.abs().mean()) * 100 / capacity, 3),
                          bias_soc_pp=round(float(total.mean()) * 100 / capacity, 3))
        windows[str(hours)] = result
    return predicted.to_numpy(), windows
