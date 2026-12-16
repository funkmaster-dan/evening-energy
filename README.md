# ToU Discharge Forecaster

How much battery energy can you sell during a peak tariff window without buying it back later? Set the chance of extra grid imports you’re willing to accept. The forecaster compares export schedules over the next **24–72 hours** and recommends the one that delivers the most energy on average within that limit.

It runs on your own server, learns from Home Assistant history and uses Open-Meteo weather forecasts. You can use it for planning alone or send the recommendation to a [Home Assistant automation](#use-the-recommendation-in-home-assistant).

[Install](#install-with-docker-compose) · [Set the risk limit](#choose-your-import-risk) · [Check results](#check-how-the-plan-performed) · [Releases](https://github.com/funkmaster-dan/evening-energy/releases)

![Live forecast showing the recommended cap, expected battery export in each evening window, and predicted home demand and solar production](docs/images/dashboard.png)

*The screenshots show real forecasts from one installation. The numbers above each export window are expected deliveries to the grid.*

## Upgrading to 2.0

**The old Conservative, Middle and Optimistic plans and their API fields have been removed.** Disable automations that start forced discharge from a scenario sensor before upgrading. Confirm that forced discharge is off. Update the app first, then install [Energy Excess 0.3](https://github.com/funkmaster-dan/ha-energy-excess/releases/tag/v0.3.0). Replace the old trigger with **Should export** and check the stop conditions before enabling control.

For an existing Git checkout on the main branch, run `git pull --ff-only` and `docker compose up -d --build` from the project directory. Existing installations start with a 10% risk limit. Review it in Settings.

## Install with Docker Compose

You’ll need a Home Assistant instance with recorded power and battery history, a host with Docker Compose, and internet access for weather data.

```sh
git clone https://github.com/funkmaster-dan/evening-energy.git
cd evening-energy
docker compose up -d --build
```

Open [the web app](http://localhost:8099) on the Docker host or use the host’s address on port 8099. Keep it on a trusted private network. The app has no sign-in. Its `./data` directory contains credentials, readings, settings and trained models.

1. **Connect Home Assistant.** In Settings, enter a URL reachable from the container and a long-lived access token. Save and select **Test saved connection**.
2. **Choose readings.** Under **Live sensor data**, select home consumption, solar production, signed battery power and state of charge. Use whole-home consumption, excluding battery charging. Check sensor units and availability.
3. **Describe the system.** Set location, time zone and forecast length. Enter usable battery capacity, charge and discharge limits, minimum charge and extra reserve. Use a combined solar sensor or configure individual panel groups.
4. **Enter your tariff windows.** Set allowed grid charging and battery export times. Match the controller’s power settings. The grid allowance covers both household use and battery charging during each charging window.
5. **Train the models.** Open **Models → Update all models**. Check that consumption, solar and battery models are in use. The planner waits for compatible models and a fresh battery reading before issuing advice.

## Choose your import risk

Open **Settings → Charging and export schedules**. Set **Maximum risk of additional unplanned imports** and save. A lower percentage can reduce the amount offered for export.

![Charging and export settings with a percentage risk limit, grid allowance and evening export window](docs/images/risk-settings.png)

At the default **10%**, up to one in ten simulated futures may experience extra unplanned imports because of the entire schedule. Each simulation runs twice with the same household demand, sunlight and starting charge. One run follows the proposed schedule and the other has no discretionary export.

For example, if both runs need 1 kWh from the grid overnight, exporting added nothing. If the export run needs 1.4 kWh, the increase is 0.4 kWh. The planner sums positive increases beyond scheduled allowances. Later savings cannot cancel earlier increases. A path counts against the limit when the sum exceeds 0.01 kWh.

The planner tries balanced schedules and schedules that favour earlier or later windows. It adjusts caps in 0.01 kWh steps and chooses the best feasible result it finds. It optimises expected kWh, assumes you have already chosen the profitable hours and can miss a better allocation.

**The percentage is a simulation estimate.** Even a 0% limit cannot guarantee zero extra imports in practice. Forecast errors, controller delays and repeated changes to the schedule can all affect the outcome.

## Read the recommendation

| Display | How to use it |
| --- | --- |
| Recommended export cap | Upper limit for the current or next window. Household demand takes priority. |
| Expected export | Average battery energy delivered to the grid across the simulations. This is the value shown on the chart. |
| Export now / Hold now | Current recommendation. A future window can have a positive cap while the current signal is off. |
| Additional import risk | Chance that the schedule increases unplanned imports over the full forecast. |
| Any unplanned grid use | Includes imports that would have happened even with no export. |

The charge line shows the median at each point. Shading covers the middle 80% of simulations at that time. Household demand can use the extra reserve. The simulator stops discretionary export at the reserve.

Select **No export** to compare battery trajectories. This changes only the display. Expand **Plan risks and energy totals** to see the schedule and how large additional imports could be when they occur.

![Window caps beside expected export, with whole-forecast import probabilities and energy totals](docs/images/battery-projection.png)

## Use the recommendation in Home Assistant

Install [Energy Excess](https://github.com/funkmaster-dan/ha-energy-excess) and point it at the app. Use **Should export** for control. A positive energy forecast alone can refer to tomorrow.

The [example automation](home_assistant/README.md) checks the tariff window and stops forced discharge when advice expires or becomes unavailable. Adapt the entity IDs and hours to your installation. The app issues advice. Your battery controller executes it.

### HTTP API

| Read endpoint | Data |
| --- | --- |
| `/api/excess` | `ready`, `should_export`, `export_until`, `valid_until`, `planned_export_kwh`, `expected_export_kwh` and risk |
| `/api/forecast` | Full trajectories, `export_windows` and `outcomes` under `soc_projections.recommended` and `soc_projections.none` |
| `/api/battery-outcomes` | Captured plans, subsequent measurements and replay summaries |

`import_risk_percent` uses 0–100. `additional_import_probability` uses 0–1. Treat a failed request, missing permission, or either deadline passing as a stop condition. Refresh the signal while discharging.

## Check how the plan performed

Open **Past exports and reserve levels** on Overview. The app keeps up to 30 windows, using the last valid forecast before each begins. It estimates battery export from measured power when the window closes. Reserve and import comparisons wait for the full forecast to finish.

The replay applies the original fixed schedule to measured consumption and solar, then runs the same battery model without export. This helps separate extra imports from grid use the home would have needed anyway. A controller that follows refreshed advice can behave differently. Rates exclude missing or pending readings, and overlapping forecasts share observations.

## Maintain the models

![Models page with active household, solar and battery models and automatic update status](docs/images/models.png)

**Update all models** trains one model at a time and activates successful updates. A model awaiting manual review is skipped. Under **Manage**, enable daily, weekly or monthly updates, or use **Prepare readings → Train new model → Use new model** to review changes yourself.

Consumption and solar models learn from recorded readings and weather history. The app checks forecasts against held-out readings. Battery calibration estimates charging and discharging efficiency from uninterrupted sessions and estimates standby loss when there is enough variation in power.

<img src="docs/images/calibration.png" width="560" alt="Home consumption model compared with measured power over its test period">

If the forecast looks wrong, check the sensor history, time zone, power units, battery capacity and charging schedule first. Model error charts cover individual forecasts. The replay above is the place to assess the export decision.

[Changelog](CHANGELOG.md) · [MIT licence](LICENSE)
