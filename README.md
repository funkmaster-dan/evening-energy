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

Switch among **Conservative**, **Middle**, **Optimistic**, and **No export** to see how the battery trajectory changes. The conservative scenario assumes lower solar production and higher consumption. The planner checks all scheduled windows across the forecast horizon before allocating export.

![Live battery projection with scenario range, charging and export windows, and cumulative energy totals](docs/images/battery-projection.png)

## Keep models current

The Models page shows data coverage and compares forecasts against recorded readings. Consumption and solar train on local sensor history paired with [ERA5 reanalysis](https://open-meteo.com/en/docs/historical-weather-api). Final validation replays archived weather forecasts from the original issue times.

Enable **Train automatically** for any model to prepare fresh data, train, and activate successful results on a daily, weekly, or monthly schedule. Consumption and solar support rolling and growing history windows. Training runs one model at a time, and a pending manual candidate pauses that model’s schedule.

![Active consumption model showing measured versus predicted power on validation dates](docs/images/calibration.png)

## Use the results in Home Assistant

Install [Energy Excess](https://github.com/funkmaster-dan/ha-energy-excess) through HACS to expose battery excess and achievable export as sensors. Use them in dashboards or in your own [export automation](home_assistant/README.md). Custom integrations can read `GET /api/excess` for allowances and readiness, or `GET /api/forecast` for the full forecast.

[Changelog](CHANGELOG.md) · [MIT license](LICENSE)
