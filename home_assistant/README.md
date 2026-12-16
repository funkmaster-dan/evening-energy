# Home Assistant export control

Energy Excess 0.3 reads the risk-based forecast from the app. Configure the import risk limit, reserve, times and power in the app. Match the power and allowed hours to your controller.

Adapt [the portal automation](portal_risk_forecast_automation.yaml) to your **Should export** binary sensor and force discharge switch. Keep the existing automation ID when replacing an older rule. Disable competing rules that control the same switch.

The example checks permission at startup, on sensor state changes and each minute. It turns forced discharge off outside the allowed hours or when advice is unavailable or expired. An offline Home Assistant cannot stop an already running inverter command. Set an appropriate timeout and minimum charge on the controller.
