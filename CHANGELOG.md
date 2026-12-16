# Changelog

## v2.0.0

- Replace the three export scenarios with a single schedule governed by a configurable limit on additional unplanned imports. The default is 10% across the forecast.
- Label chart windows with expected delivery and show caps, import severity and the no-export comparison separately.
- Replay the original schedule and a no-export baseline with measured consumption and solar after the forecast ends.
- Replace scenario API fields with a time-limited export signal and risk metrics. Upgrade the app before Energy Excess 0.3 and migrate old automation triggers.

## v1.7.0

- Set export targets independently for each window while carrying forward simulated charge and grid use. An earlier export can proceed if the battery recovers before an unrelated shortfall.
- Show planned kWh above each window and separate window success from full forecast risks. The forecast API now includes each window’s success probability.
- Put plan selection and the battery chart first on Overview. Simplify mobile totals, model management, settings and error messages.

## v1.6.0

- Plan export across all tariff windows using the same simulated consumption and solar paths. Each plan accounts for battery reserve and grid import limits.
- Compare predicted export delivery and reserve risks with recorded outcomes for up to 30 windows. Tracking begins with new forecasts after the upgrade.
- Estimate battery efficiency and standby loss from charging and discharging sessions. Review energy errors over 6, 12 and 24 hours.
- Use recent consumption trends and temperature history for demand forecasts. Tune solar forecasts against archived weather forecasts for each forecast horizon.
- Choose **Calibrate and activate all** on the Models page to retrain and activate models in one run. Models with pending candidates are skipped.

## v1.5.0

- Fit consumption and solar models with Open-Meteo ERA5 reanalysis. Solar also uses ERA5 for model selection and calibration. Final validation uses archived issued forecasts.
- Sample consumption training issues across the full prepared history and gradually reduce the weight of readings older than one year.
- Use available ERA5 coverage to select consumption stopping windows when archived forecasts are sparse. Keep recent measured consumption in the clock profile while ERA5 data is pending.
- Prepare consumption and solar datasets again before retraining.

## v1.4.0

- Schedule automatic training for consumption, solar and battery models. Successful runs activate the new model, and pending manual candidates pause automatic training.
- Preview rolling and growing history windows for consumption and solar. Rolling windows use recent completed days, and growing windows keep a fixed start date.
- Preserve manual data exclusions and restorations during scheduled retraining.

## v1.3.1

- Keep forecasts refreshing through temporary Open-Meteo failures by reusing recent weather and current Home Assistant battery readings.
- Reuse the last forecast after restart and show when a forecast uses cached weather.
- Retry failed refreshes sooner and continue polling Home Assistant during a forecast refresh.
- Keep export allowances at zero once required inputs or the forecast expire.

## v1.3.0

- Log full tracebacks and chained exceptions when scheduled or manual forecast refreshes fail, exposing the original weather, connection or cache error.
- Preserve the existing dashboard error messages and forecast expiry behavior.

## v1.2.2

- Show consumption and solar history as interpolated hourly averages, matching the forecast presentation.
- Keep completed-hour averages fixed and connect the latest hour's average so far to its measurement cutoff using the same solid line.
- Preserve five-minute battery history and clarify the power averaging basis in chart tooltips.

## v1.2.1

- Replace routine model searches with bounded LightGBM fitting and energy-aware stopping on chronological development forecasts.
- Save stopping and validation forecasts during preparation so training and candidate activation can run offline.
- Preserve prepared data and pending candidates across code updates; keep active model inputs independent of new preparations.
- Keep forecasts refreshing during training and compare active/candidate metrics on identical validation issues.

## v1.2.0

- Add combined solar production models using one measured AC sensor, panel counts and bank orientations.
- Compare solar mean and median forecasts with physical and residual alternatives, with chronological uncertainty calibration and clearer validation reports.
- Share data-preparation logic, exclude history before recorded readings begin, and detect stuck power readings while preserving normal nighttime zeros and full battery charge.
- Remove the inverter-efficiency calibration model and its forecast multiplier.
- Reorganize Settings into Basic settings, Live sensor data, Battery, Solar array, Time of use and Advanced cards.
- Keep candidate-only validation separate from paired model comparisons and respect training cutoffs during filtering.
- Clear outdated prepared datasets and pending candidates after code updates; recorded history, settings and active models are retained. Prepare data again before training.

## v1.1.0

- Simulate every charging and export window in the forecast, with separate export allowances allocated in time order while protecting household needs and reserve.
- Show 24 hours of recorded consumption, solar and battery charge, plus Open-Meteo recent-past temperature, before the forecast boundary.
- Add cumulative consumption, solar, export and grid-import summaries at 24-hour steps through the configured horizon.
- Compact the Overview, Models and Settings layouts, with chart summaries alongside plots on wide screens.
- Keep scenario labels and zero-export values in sync, and correct partial-hour power-chart interpolation.
- Default Models to configured live sensors, remove duplicate Settings controls, and require a 24–72-hour forecast length.
- Refresh the README and screenshots for the current interface.

## v1.0.0

- Local Home Assistant consumption, solar and battery forecasting with separate LightGBM models for home use and each panel orientation.
- Overview with live readings, consumption/solar uncertainty bands, temperature, synchronized chart inspection and battery charge projections.
- Conservative, middle and optimistic day/night energy scenarios with separate stored battery excess and achievable grid export.
- Multiple charging and export windows, overnight schedules, shared charging import budgets and per-window rates capped by inverter limits.
- Minimum charge and additional reserve checks across the complete forecast horizon, with zero allowances when inputs or calibration are not ready.
- Prepare/train/review/activate workflow with history coverage, quality reports, validation charts and explicit candidate selection.
- Sensor roles for battery and inverter calibration, history-only consumption sources, nighttime solar checks and map-based location settings.
- Read-only forecast reporting through the separate Energy Excess Home Assistant integration.
- Rewritten documentation and current screenshots captured from the app running in local Podman, with location and connection details excluded.
