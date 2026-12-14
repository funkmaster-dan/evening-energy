# ToU Discharge Forecaster

**Plan battery exports for each tariff window and see how much charge you’re likely to have left.**

[![Latest release](https://img.shields.io/github/v/release/funkmaster-dan/evening-energy)](https://github.com/funkmaster-dan/evening-energy/releases)
[![MIT license](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A self-hosted web app for homes with solar, a battery, and time-of-use tariffs. It learns from Home Assistant history and uses Open-Meteo weather forecasts to project home consumption, solar production, and battery charge for the next **24–72 hours**. Your battery controller or Home Assistant automation handles charging and export.

![Overview with planned kWh above each export window, battery charge, home power use, solar power and temperature](docs/images/dashboard.png)

*Screenshots show actual readings and results from one live installation.*

## Get started

You’ll need Docker Compose, a reachable Home Assistant instance with recorded sensor history, and internet access for weather data.

```bash
git clone https://github.com/funkmaster-dan/evening-energy.git
cd evening-energy
docker compose up -d --build
```

1. Open [the app on port 8099](http://localhost:8099). Under **Settings → Home Assistant**, enter the URL and a long-lived access token. Save your changes and select **Test saved connection**.
2. Under **Live sensor data**, choose home power, solar output, signed battery power and battery charge. Check the sensor status after saving.
3. Set the location, time zone, battery limits and reserve. Under **Solar array**, choose one sensor per panel group or a combined solar-only sensor. Match **Charging and export schedules** to your battery automation.
4. Open **Models**. Select **Update all models** to train and use successful models automatically. To review each model first, select **Manage**, choose training and testing dates, then select **Prepare readings → Train new model → Use new model**.

Keep the app on a trusted private network. It has no sign-in. The mounted `./data` directory stores your Home Assistant token, settings and models.

## Read the forecast

Choose an **Export plan** on Overview. This changes the forecast you see. Your battery controller or Home Assistant automation decides what the battery does.

| Plan | Success target for each window |
| --- | --- |
| Conservative | At least 90% of simulations |
| Middle | At least 50% |
| Optimistic | At least 10% |
| No export | Shows how the battery would perform without planned exports |

**Planned battery export** is the target for the current or next window. **Spare energy** is stored energy above forecast home needs and reserve. Battery losses, power limits and time remaining can reduce how much of that energy reaches the grid.

The battery chart labels each export window in kWh. The line shows median charge, and the shading covers the middle 80% of simulated charge levels at each point in time. Expand **Plan risks and energy totals** to see the chance of meeting each target and the average energy the simulations actually delivered.

![Export targets and success rates by window, full forecast risks and cumulative energy totals](docs/images/battery-projection.png)

### Why tomorrow can still have an export target

Each simulation carries forward the battery charge and grid use left by earlier exports. If tonight’s export falls short but the battery recharges tomorrow, tomorrow’s window can still meet its own target.

For each window, the planner compares two forecasts with identical home use, solar production and earlier exports. Only one includes the proposed export. It counts as a success if the battery delivers the target without creating or worsening a reserve or grid shortfall. Before and during any existing shortfall, the charge must catch up to the level it would have reached without that export.

**Full forecast** asks a stricter question. Did the battery deliver every target, keep its reserve and stay within grid allowances for the entire forecast? That probability can be much lower than the chance of success in any single window.

### Check past export windows

Open **Past exports and reserve levels** below the battery chart to compare simulated probabilities with observed rates for the selected plan. The app saves the last ready forecast still valid at the start of each export window, up to 30 windows. Tracking starts with new forecasts. The same history is available at `GET /api/battery-outcomes`.

After each window closes, the app estimates battery export from local Home Assistant power samples, excluding solar surplus and discharge used at home. Only positive targets count toward delivery. When the full forecast ends, it compares the lowest measured charge with the original reserve and checks imports against the original charging allowances. The combined result requires meeting every scheduled target within the delivery tolerance and respecting reserve and import limits. Extra export in one window cannot cover a shortfall in another. Rates exclude pending readings and gaps longer than five minutes or three polling intervals, whichever is longer. Overlapping forecasts share observations. The app cannot tell which plan the external controller followed, so these comparisons describe observed operation and cannot establish what would have happened under a different plan.

## Keep models current

![Model status, last training times and controls for managing individual models](docs/images/models.png)

On **Models**, select **Update all models** for a one-time run. It refreshes history and activates each successful model in turn, even if scheduled training is off. The app skips models waiting for review. A failure leaves that model active and the run continues. Successful runs count toward the next scheduled training date.

Enable **Update automatically** for any model to prepare fresh data, train, and activate successful results on a daily, weekly, or monthly schedule. Consumption and solar support rolling and growing history windows. Training runs one model at a time, and a new model waiting for review pauses that model’s schedule.

Select **Manage** to compare predictions with measured readings. **Understanding accuracy** explains the error measures.

![Current home consumption model compared with actual readings over the test period](docs/images/calibration.png)

### Battery calibration

Battery calibration uses uninterrupted charging and discharging sessions to estimate efficiency. When power varies enough, it also estimates standby loss. Compare the new model with the current one over 6, 12 and 24 hours. If efficiency reaches its physical limit, check the usable capacity and whether the power sensor measures the AC side of the inverter.

<details>
<summary>How consumption and solar models learn from history</summary>


The Models page shows data coverage and compares forecasts against recorded readings. Consumption and solar train on local sensor history paired with [ERA5 reanalysis](https://open-meteo.com/en/docs/historical-weather-api). Solar also trains on archived weather forecasts with their lead times. Forecasts for the same measured hour share the weight of one extra training example.

**Train new model** and scheduled training automatically compare three LightGBM configurations for each solar bank or combined array. They use up to two chronological periods to select the settings, tree counts and mean or median forecast. A later period estimates daylight corrections for 0–24, 24–48 and 48–72 hours. Where fewer than 24 distinct daylight hours are available, the model uses a pooled correction when possible.

A separate period checks whether applying none, half or all of the point correction gives the best energy and hourly accuracy. Without enough separate evidence, the point correction stays off. The P10, P50 and P90 corrections are independent of that choice. The selected model is refitted on the training history and assessed on separate validation dates. No model settings are required.

Consumption compares the last 6 and 24 hours of settled usage with typical usage at the same local hours on weekdays or weekends. For each forecast hour it also uses the preceding 24 hours of average temperature and accumulated heating and cooling demand below 18 °C and above 24 °C. Model selection gives the period from export start to the next charge window the same weight as the 24-hour forecast, three times that of each longer horizon.

</details>

<details>
<summary>Compare solar forecasting methods from the command line</summary>

To compare solar point forecasts on prepared datasets, run `docker compose exec -T evening-energy python -m scripts.forecast_experiment solar-residual`. Add `--models solar-east` to limit the run to one dataset. The command refits the current LightGBM pipeline, a scaled tilted-irradiance model and the same physical model with LightGBM predicting its remaining error. Each uses its own daylight bias correction from earlier issued forecasts. No candidate or active model is changed.

The private JSON output reports daylight power errors and daily, 24, 48 and 72-hour energy errors on identical held-out forecasts. A relative score below 1 favours the alternative. Positive bias means overprediction. Paired intervals estimate the change in absolute error by issue day, accounting for overlapping forecasts in blocks.

</details>

## Use the results in Home Assistant

Install [Energy Excess](https://github.com/funkmaster-dan/ha-energy-excess) through HACS to expose battery excess and achievable export as sensors. Use them in dashboards or in your own [export automation](home_assistant/README.md). Custom integrations can read `GET /api/excess` for allowances and readiness, or `GET /api/forecast` for the full forecast.

The forecast API reports three probabilities under `soc_projections.<plan>`. Use `low` for Conservative, `middle` for Middle, `high` for Optimistic or `none` for No export.

| Field | What counts as success |
| --- | --- |
| `export_windows[].success_probability` | This window delivers its target without creating or worsening a shortfall. A zero target returns `null`. |
| `outcomes.export_success_probability` | All exports are delivered without creating or worsening a shortfall compared with no export. |
| `outcomes.schedule_success_probability` | Every target and limit is met, including limits that would have been missed even without export. |

[Changelog](CHANGELOG.md) · [MIT license](LICENSE)
