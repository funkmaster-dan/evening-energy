# ToU Discharge Forecaster

**See how much energy your home battery can export in the next tariff window while keeping enough for home use and reserve.**

[![Latest release](https://img.shields.io/github/v/release/funkmaster-dan/evening-energy)](https://github.com/funkmaster-dan/evening-energy/releases)
[![MIT license](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A self-hosted web app for homes with solar, a battery, and time-of-use tariffs. It learns from Home Assistant history and uses Open-Meteo weather forecasts to project home consumption, solar production, and battery charge for the next **24–72 hours**. Your battery controller or Home Assistant automation handles charging and export.

![Live overview showing export, battery charge, and the consumption, solar, and temperature forecast](docs/images/dashboard.png)

*Screenshots show actual readings and results from one live installation.*

## Get started

You’ll need Docker Compose, a reachable Home Assistant instance with recorded sensor history, and internet access for weather data.

```bash
git clone https://github.com/funkmaster-dan/evening-energy.git
cd evening-energy
docker compose up -d --build
```

1. Open [the app on port 8099](http://localhost:8099). In **Settings**, enter your Home Assistant URL and a long-lived access token, then select sensors for whole-home power, solar generation, signed battery power, and battery charge percentage.
2. Set your location, timezone, panel orientations, battery capacity and limits, and grid charging and export windows. Use a separate production sensor per solar bank or one combined solar-only sensor.
3. In **Models**, choose training and validation dates, then select **Prepare data → Train candidate** for consumption, solar, and battery efficiency. Review each result and select **Use candidate** to activate it.

Keep the service on a trusted private network. The app has no sign-in, and its mounted `./data` directory stores your Home Assistant token, settings, and models.

## Plan your export

| Dashboard metric | What it tells you |
| --- | --- |
| **Battery excess** | Stored energy above forecast household needs, minimum charge, and reserve. |
| **Achievable export** | Energy that can reach the grid in the current or next export window, accounting for home demand, battery losses, power limits, and time. |

The planner runs each sampled hourly consumption and solar trajectory through the battery model. **Conservative**, **Middle** and **Optimistic** target success in at least 90%, 50% and 10% of simulations respectively. Each plan fixes one export amount per window in time order. Success requires delivering the whole schedule, maintaining reserve and staying within grid import allowances throughout the forecast. If even **No export** misses a target, the corresponding allowance is zero.

The chart shows median battery charge with a P10–P90 band at each time. Power and energy flows are averages. The dashboard and `/api/forecast` (under `soc_projections.<plan>.outcomes`) report simulated risks and mean charge at the start of the next grid charging window, including the current window if active.

### Check past export windows

Open **Recorded export and reserve outcomes** below the battery chart to compare simulated probabilities with observed rates for the selected plan. The app saves the last ready forecast still valid at the start of each export window, up to 30 windows. Tracking starts with new forecasts. The same history is available at `GET /api/battery-outcomes`.

After each window closes, the app estimates battery export from local Home Assistant power samples, excluding solar surplus and discharge used at home. Only positive targets count toward delivery. When the full forecast ends, it compares the lowest measured charge with the original reserve and checks imports against the original charging allowances. The combined result requires meeting every scheduled target within the delivery tolerance and respecting reserve and import limits. Extra export in one window cannot cover a shortfall in another. Rates exclude pending readings and gaps longer than five minutes or three polling intervals, whichever is longer. Overlapping forecasts share observations. The app cannot tell which plan the external controller followed, so these comparisons describe observed operation and cannot establish what would have happened under a different plan.

![Live battery projection with scenario range, charging and export windows, and cumulative energy totals](docs/images/battery-projection.png)

## Keep models current

On **Models**, select **Calibrate and activate all** for a one-time run. It refreshes history and activates each successful model in turn, even if scheduled training is off. Models with pending candidates are skipped. A failure leaves that model active and the run continues. Successful runs count toward the next scheduled training date.

Enable **Train automatically** for any model to prepare fresh data, train, and activate successful results on a daily, weekly, or monthly schedule. Consumption and solar support rolling and growing history windows. Training runs one model at a time, and a pending manual candidate pauses that model’s schedule.

### Battery calibration

Battery calibration uses uninterrupted charging and discharging sessions to estimate efficiency. When power varies enough, it also estimates standby loss. Compare the candidate with the active model over 6, 12 and 24 hours. If efficiency reaches its physical limit, check the usable capacity and whether the power sensor measures the AC side of the inverter.

### Consumption and solar training

The Models page shows data coverage and compares forecasts against recorded readings. Consumption and solar train on local sensor history paired with [ERA5 reanalysis](https://open-meteo.com/en/docs/historical-weather-api). Solar also trains on archived weather forecasts with their lead times. Forecasts for the same measured hour share the weight of one extra training example.

**Train candidate** and scheduled training automatically compare three LightGBM configurations for each solar bank or combined array. They use up to two chronological periods to select the settings, tree counts and mean or median forecast. A later period estimates daylight corrections for 0–24, 24–48 and 48–72 hours. Where fewer than 24 distinct daylight hours are available, the model uses a pooled correction when possible.

A separate period checks whether applying none, half or all of the point correction gives the best energy and hourly accuracy. Without enough separate evidence, the point correction stays off. The P10, P50 and P90 corrections are independent of that choice. The selected model is refitted on the training history and assessed on separate validation dates. No model settings are required.

Consumption compares the last 6 and 24 hours of settled usage with typical usage at the same local hours on weekdays or weekends. For each forecast hour it also uses the preceding 24 hours of average temperature and accumulated heating and cooling demand below 18 °C and above 24 °C. Model selection gives the period from export start to the next charge window the same weight as the 24-hour forecast, three times that of each longer horizon.

![Active consumption model showing measured versus predicted power on validation dates](docs/images/calibration.png)

<details>
<summary>Compare solar forecasting methods from the command line</summary>

To compare solar point forecasts on prepared datasets, run `docker compose exec -T evening-energy python -m scripts.forecast_experiment solar-residual`. Add `--models solar-east` to limit the run to one dataset. The command refits the current LightGBM pipeline, a scaled tilted-irradiance model and the same physical model with LightGBM predicting its remaining error. Each uses its own daylight bias correction from earlier issued forecasts. No candidate or active model is changed.

The private JSON output reports daylight power errors and daily, 24, 48 and 72-hour energy errors on identical held-out forecasts. A relative score below 1 favours the alternative. Positive bias means overprediction. Paired intervals estimate the change in absolute error by issue day, accounting for overlapping forecasts in blocks.

</details>

## Use the results in Home Assistant

Install [Energy Excess](https://github.com/funkmaster-dan/ha-energy-excess) through HACS to expose battery excess and achievable export as sensors. Use them in dashboards or in your own [export automation](home_assistant/README.md). Custom integrations can read `GET /api/excess` for allowances and readiness, or `GET /api/forecast` for the full forecast.

[Changelog](CHANGELOG.md) · [MIT license](LICENSE)
