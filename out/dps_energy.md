# Embedded DPS: forecasting accuracy, transmitted messages and estimated energy

TEST split. Networks int8 (bit-exact with TFLite Micro on the ESP32-S3), mean over 5 seeds. DPS: single variable, anchored 24-step plan with re-basing. Dataset rows = mean over temperature, humidity, pressure and wind speed (the variables all three datasets share). Energy per variable and hour without sensing / deep sleep (equal in all schemes): E = inferences * E_inf + messages * E_tx; E_inf from the int8 inference time measured on the ESP32-S3 per architecture (LSTM 10.72 ms, MLP 0.82 ms, CNN-LSTM 6.77 ms; AR-X from its MACs at the MLP rate) at 87.9 mA, 3.3 V; E_tx from datasheet currents (energy_model.py). Saving = 1 - E / E_periodic, where periodic sends every sample (1 / h hourly, 3 / h at 20 min, 6 / h at 10 min). At 20 / 10 min the model window is 24 steps = 8 / 4 h and every dataset is cut to its last 15 months (= all of SOLETE).

## SOLETE (Risø, DK), hourly

Test: 1646 samples (1646 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 3.329 | 1.969 ± 0.083 | 1.975 ± 0.065 | **1.936** ± 0.041 | CNN-LSTM | CNN-LSTM +41.9 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.144 | 0.074 ± 0.001 | **0.072** ± 0.001 | 0.072 ± 0.001 | LSTM | LSTM +50.0 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 1.837 | 1.982 ± 0.103 | **1.680** ± 0.032 | 1.726 ± 0.059 | LSTM | LSTM +8.6 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 1.372 | 1.066 ± 0.022 | **1.042** ± 0.009 | 1.046 ± 0.011 | LSTM | LSTM +24.1 % vs Persistence (send-on-delta) |
| GHI[kW1m2] | 0.255 | 0.064 ± 0.001 | 0.065 ± 0.000 | **0.064** ± 0.000 | CNN-LSTM | CNN-LSTM +75.1 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 42.6 | 10.3 | **275.83 (57.4 %)** | **32.38 (57.4 %)** | **8.41 (57.4 %)** | **5.26 (57.4 %)** | **87.20 (57.4 %)** |
| | MLP | 59.4 | 14.3 | 384.18 (40.6 %) | 45.23 (40.4 %) | 11.85 (39.9 %) | 7.47 (39.5 %) | 121.55 (40.6 %) |
| | LSTM | 50.0 | 12.1 | 324.82 (49.8 %) | 39.51 (48.0 %) | 11.42 (42.1 %) | 7.73 (37.4 %) | 103.75 (49.3 %) |
| | CNN-LSTM | 50.5 | 12.2 | 327.69 (49.3 %) | 39.35 (48.2 %) | 10.96 (44.4 %) | 7.23 (41.4 %) | 104.27 (49.0 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 24.0 | 5.9 | **155.01 (76.0 %)** | **18.20 (76.0 %)** | **4.73 (76.0 %)** | **2.96 (76.0 %)** | **49.00 (76.0 %)** |
| | MLP | 29.0 | 7.1 | 187.32 (71.0 %) | 22.05 (71.0 %) | 5.78 (70.7 %) | 3.64 (70.5 %) | 59.26 (71.0 %) |
| | LSTM | 24.4 | 6.0 | 158.34 (75.5 %) | 19.28 (74.6 %) | 5.59 (71.7 %) | 3.79 (69.3 %) | 50.59 (75.3 %) |
| | CNN-LSTM | 24.0 | 5.9 | 155.67 (75.9 %) | 18.71 (75.4 %) | 5.22 (73.5 %) | 3.45 (72.1 %) | 49.55 (75.8 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 12.8 | 3.4 | 82.51 (87.2 %) | 9.69 (87.2 %) | 2.52 (87.2 %) | 1.57 (87.2 %) | 26.08 (87.2 %) |
| | MLP | 11.6 | 3.2 | 75.06 (88.4 %) | 8.84 (88.4 %) | 2.32 (88.2 %) | 1.46 (88.1 %) | 23.75 (88.4 %) |
| | LSTM | 9.7 | 2.8 | 63.32 (90.2 %) | 7.75 (89.8 %) | 2.28 (88.5 %) | 1.56 (87.4 %) | 20.26 (90.1 %) |
| | CNN-LSTM | 9.4 | 2.7 | **60.83 (90.6 %)** | **7.33 (90.3 %)** | **2.07 (89.5 %)** | **1.37 (88.9 %)** | **19.38 (90.5 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 47.0 | 58.4 ± 5.9 | 52.1 ± 4.6 | 50.6 ± 5.0 | Persistence (send-on-delta) |
| TEMPERATURE[degC] | 5 % | 22.2 | 24.0 ± 4.9 | 20.3 ± 2.6 | 19.0 ± 2.1 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 10.3 | 9.3 ± 1.7 | 8.6 ± 0.8 | 7.7 ± 0.4 | CNN-LSTM |
| HUMIDITY[%] | 2 % | 59.2 | 79.8 ± 3.5 | 74.9 ± 2.0 | 76.2 ± 1.3 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 44.3 | 52.6 ± 6.4 | 46.4 ± 3.7 | 45.7 ± 3.0 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 28.0 | 25.1 ± 5.9 | 20.2 ± 1.8 | 19.5 ± 1.0 | CNN-LSTM |
| Pressure[mbar] | 2 % | 9.6 | 28.3 ± 10.9 | 11.6 ± 0.9 | 12.5 ± 2.0 | Persistence (send-on-delta) |
| Pressure[mbar] | 5 % | 3.2 | 4.7 ± 0.7 | 3.5 ± 0.1 | 3.7 ± 0.3 | Persistence (send-on-delta) |
| Pressure[mbar] | 10 % | 1.2 | 1.2 ± 0.1 | 1.1 ± 0.1 | 1.2 ± 0.2 | LSTM |
| WIND_SPEED[m1s] | 2 % | 54.9 | 71.0 ± 3.2 | 61.3 ± 1.3 | 62.7 ± 1.4 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 26.2 | 34.5 ± 3.6 | 27.3 ± 0.7 | 27.6 ± 1.2 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 11.5 | 10.8 ± 0.7 | 9.1 ± 0.5 | 9.1 ± 0.2 | LSTM |
| GHI[kW1m2] | 2 % | 61.7 | 56.4 ± 1.0 | 56.3 ± 2.3 | 54.0 ± 1.8 | CNN-LSTM |
| GHI[kW1m2] | 5 % | 50.9 | 32.6 ± 1.0 | 33.2 ± 0.5 | 32.8 ± 1.0 | MLP |
| GHI[kW1m2] | 10 % | 36.0 | 17.1 ± 0.6 | 18.2 ± 0.4 | 18.0 ± 0.6 | MLP |

## Jena Climate (DE), hourly

Test: 10520 samples (10520 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 3.118 | 1.831 ± 0.020 | 1.798 ± 0.007 | **1.786** ± 0.008 | CNN-LSTM | CNN-LSTM +42.7 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.124 | 0.071 ± 0.001 | 0.070 ± 0.000 | **0.070** ± 0.000 | CNN-LSTM | CNN-LSTM +43.7 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 2.595 | 2.303 ± 0.059 | 2.195 ± 0.014 | **2.170** ± 0.005 | CNN-LSTM | CNN-LSTM +16.4 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 1.188 | 0.909 ± 0.009 | **0.901** ± 0.005 | 0.907 ± 0.008 | LSTM | LSTM +24.2 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 45.1 | 10.9 | 291.84 (54.9 %) | 34.26 (54.9 %) | 8.90 (54.9 %) | 5.57 (54.9 %) | 92.26 (54.9 %) |
| | MLP | 43.5 | 10.5 | 281.63 (56.5 %) | 33.16 (56.3 %) | **8.69 (55.9 %)** | **5.48 (55.6 %)** | 89.10 (56.4 %) |
| | LSTM | 40.2 | 9.7 | **261.18 (59.6 %)** | 31.77 (58.2 %) | 9.18 (53.5 %) | 6.21 (49.7 %) | 83.42 (59.2 %) |
| | CNN-LSTM | 40.3 | 9.7 | 261.75 (59.5 %) | **31.43 (58.6 %)** | 8.75 (55.6 %) | 5.78 (53.2 %) | **83.29 (59.3 %)** |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 23.7 | 5.8 | 153.05 (76.3 %) | 17.97 (76.3 %) | 4.67 (76.3 %) | 2.92 (76.3 %) | 48.38 (76.3 %) |
| | MLP | 20.8 | 5.2 | 134.44 (79.2 %) | 15.83 (79.2 %) | **4.15 (79.0 %)** | **2.62 (78.8 %)** | 42.54 (79.2 %) |
| | LSTM | 19.3 | 4.8 | **125.14 (80.7 %)** | 15.24 (79.9 %) | 4.42 (77.6 %) | 3.00 (75.7 %) | 39.99 (80.4 %) |
| | CNN-LSTM | 19.3 | 4.8 | 125.31 (80.6 %) | **15.06 (80.2 %)** | 4.20 (78.7 %) | 2.78 (77.5 %) | **39.88 (80.5 %)** |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 11.4 | 3.1 | 73.94 (88.6 %) | 8.68 (88.6 %) | 2.25 (88.6 %) | 1.41 (88.6 %) | 23.38 (88.6 %) |
| | MLP | 8.4 | 2.4 | 54.12 (91.6 %) | 6.38 (91.6 %) | **1.67 (91.5 %)** | **1.06 (91.4 %)** | 17.13 (91.6 %) |
| | LSTM | 8.0 | 2.4 | **52.11 (91.9 %)** | 6.39 (91.6 %) | 1.89 (90.4 %) | 1.29 (89.5 %) | 16.68 (91.8 %) |
| | CNN-LSTM | 8.0 | 2.4 | 52.14 (91.9 %) | **6.29 (91.7 %)** | 1.78 (91.0 %) | 1.19 (90.4 %) | **16.61 (91.9 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 33.9 | 23.5 ± 1.5 | 21.6 ± 0.4 | 21.4 ± 0.2 | CNN-LSTM |
| TEMPERATURE[degC] | 5 % | 13.6 | 6.4 ± 0.2 | 6.3 ± 0.1 | 6.4 ± 0.1 | LSTM |
| TEMPERATURE[degC] | 10 % | 5.1 | 1.7 ± 0.0 | 1.7 ± 0.1 | 1.7 ± 0.1 | CNN-LSTM |
| HUMIDITY[%] | 2 % | 62.3 | 64.2 ± 4.6 | 55.9 ± 1.3 | 56.4 ± 0.3 | LSTM |
| HUMIDITY[%] | 5 % | 37.0 | 31.6 ± 2.9 | 27.0 ± 0.6 | 27.1 ± 0.3 | LSTM |
| HUMIDITY[%] | 10 % | 20.1 | 12.8 ± 0.7 | 11.8 ± 0.2 | 11.9 ± 0.1 | LSTM |
| Pressure[mbar] | 2 % | 16.9 | 15.3 ± 0.7 | 14.4 ± 0.5 | 13.8 ± 0.4 | CNN-LSTM |
| Pressure[mbar] | 5 % | 6.4 | 5.6 ± 0.1 | 6.0 ± 0.3 | 5.5 ± 0.1 | CNN-LSTM |
| Pressure[mbar] | 10 % | 2.6 | 2.4 ± 0.0 | 2.5 ± 0.1 | 2.3 ± 0.1 | CNN-LSTM |
| WIND_SPEED[m1s] | 2 % | 67.4 | 71.2 ± 0.8 | 68.8 ± 0.4 | 69.7 ± 0.9 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 37.7 | 39.5 ± 0.6 | 37.7 ± 0.3 | 38.2 ± 0.6 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 17.9 | 16.6 ± 0.2 | 16.1 ± 0.2 | 16.3 ± 0.2 | LSTM |

## NREL SRRL BMS (Golden, US), hourly

Test: 5261 samples (5261 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 4.672 | 2.676 ± 0.028 | 2.603 ± 0.011 | **2.592** ± 0.018 | CNN-LSTM | CNN-LSTM +44.5 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.145 | 0.112 ± 0.001 | 0.110 ± 0.000 | **0.109** ± 0.001 | CNN-LSTM | CNN-LSTM +24.7 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 2.190 | 2.000 ± 0.047 | 1.862 ± 0.033 | **1.861** ± 0.027 | CNN-LSTM | CNN-LSTM +15.0 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 1.876 | **1.445** ± 0.010 | 1.454 ± 0.014 | 1.446 ± 0.012 | MLP | MLP +23.0 % vs Persistence (send-on-delta) |
| GHI[kW1m2] | 0.266 | 0.060 ± 0.001 | 0.059 ± 0.000 | **0.059** ± 0.001 | CNN-LSTM | CNN-LSTM +78.0 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 49.6 | 11.9 | 320.55 (50.4 %) | 37.63 (50.4 %) | **9.77 (50.4 %)** | **6.12 (50.4 %)** | 101.33 (50.4 %) |
| | MLP | 52.7 | 12.7 | 341.02 (47.3 %) | 40.15 (47.1 %) | 10.52 (46.7 %) | 6.63 (46.3 %) | 107.89 (47.2 %) |
| | LSTM | 46.8 | 11.2 | **304.27 (53.0 %)** | 37.01 (51.3 %) | 10.69 (45.8 %) | 7.24 (41.4 %) | **97.18 (52.5 %)** |
| | CNN-LSTM | 47.1 | 11.3 | 305.80 (52.7 %) | **36.72 (51.6 %)** | 10.22 (48.2 %) | 6.75 (45.3 %) | 97.31 (52.4 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 26.4 | 6.4 | 170.54 (73.6 %) | 20.02 (73.6 %) | 5.20 (73.6 %) | 3.25 (73.6 %) | 53.91 (73.6 %) |
| | MLP | 24.8 | 6.1 | 160.45 (75.2 %) | 18.89 (75.1 %) | **4.95 (74.9 %)** | **3.12 (74.7 %)** | 50.76 (75.2 %) |
| | LSTM | 23.0 | 5.7 | **149.79 (76.8 %)** | 18.24 (76.0 %) | 5.28 (73.2 %) | 3.58 (71.0 %) | 47.86 (76.6 %) |
| | CNN-LSTM | 23.1 | 5.7 | 150.11 (76.8 %) | **18.04 (76.2 %)** | 5.03 (74.5 %) | 3.32 (73.1 %) | **47.77 (76.6 %)** |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 646.75 (0 %) | 75.93 (0 %) | 19.72 (0 %) | 12.34 (0 %) | 204.46 (0 %) |
| | Persistence (send-on-delta) | 12.4 | 3.3 | 80.18 (87.6 %) | 9.41 (87.6 %) | 2.45 (87.6 %) | 1.53 (87.6 %) | 25.35 (87.6 %) |
| | MLP | 10.5 | 2.9 | 67.73 (89.5 %) | 7.98 (89.5 %) | **2.09 (89.4 %)** | **1.32 (89.3 %)** | 21.43 (89.5 %) |
| | LSTM | 10.0 | 2.8 | 64.91 (90.0 %) | 7.94 (89.5 %) | 2.33 (88.2 %) | 1.59 (87.1 %) | 20.77 (89.8 %) |
| | CNN-LSTM | 10.0 | 2.8 | **64.74 (90.0 %)** | **7.80 (89.7 %)** | 2.20 (88.9 %) | 1.46 (88.2 %) | **20.62 (89.9 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 44.9 | 36.9 ± 1.9 | 32.3 ± 0.8 | 32.5 ± 0.7 | LSTM |
| TEMPERATURE[degC] | 5 % | 19.2 | 10.2 ± 0.2 | 9.5 ± 0.1 | 9.4 ± 0.2 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 7.7 | 3.1 ± 0.2 | 2.7 ± 0.1 | 2.7 ± 0.1 | LSTM |
| HUMIDITY[%] | 2 % | 58.1 | 65.6 ± 3.1 | 59.1 ± 1.5 | 60.2 ± 2.4 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 32.0 | 31.6 ± 2.1 | 27.7 ± 1.0 | 28.5 ± 0.7 | LSTM |
| HUMIDITY[%] | 10 % | 15.4 | 13.3 ± 0.5 | 12.4 ± 0.3 | 12.3 ± 0.2 | CNN-LSTM |
| Pressure[mbar] | 2 % | 20.1 | 29.8 ± 11.0 | 19.0 ± 1.4 | 18.8 ± 1.1 | CNN-LSTM |
| Pressure[mbar] | 5 % | 6.9 | 6.5 ± 0.2 | 6.0 ± 0.2 | 5.8 ± 0.2 | CNN-LSTM |
| Pressure[mbar] | 10 % | 2.5 | 2.4 ± 0.1 | 2.2 ± 0.1 | 2.1 ± 0.1 | CNN-LSTM |
| WIND_SPEED[m1s] | 2 % | 75.1 | 78.5 ± 1.5 | 76.9 ± 1.7 | 77.1 ± 0.5 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 47.3 | 50.9 ± 1.9 | 49.1 ± 1.5 | 48.8 ± 0.3 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 24.0 | 23.2 ± 0.9 | 22.7 ± 0.5 | 22.7 ± 0.2 | LSTM |
| GHI[kW1m2] | 2 % | 48.3 | 39.4 ± 1.6 | 39.2 ± 2.4 | 39.1 ± 2.6 | CNN-LSTM |
| GHI[kW1m2] | 5 % | 40.3 | 23.5 ± 1.0 | 22.5 ± 0.8 | 22.3 ± 0.8 | CNN-LSTM |
| GHI[kW1m2] | 10 % | 31.1 | 13.1 ± 0.4 | 12.0 ± 0.5 | 12.2 ± 0.3 | LSTM |

## SOLETE (Risø, DK), 20 min

Test: 4937 samples (1645 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 2.289 | 1.298 ± 0.055 | 1.234 ± 0.067 | **1.185** ± 0.022 | CNN-LSTM | CNN-LSTM +48.2 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.106 | 0.062 ± 0.001 | 0.060 ± 0.001 | **0.060** ± 0.001 | CNN-LSTM | CNN-LSTM +43.9 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 0.756 | 0.842 ± 0.076 | 0.706 ± 0.037 | **0.692** ± 0.031 | CNN-LSTM | CNN-LSTM +8.5 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 0.990 | 0.813 ± 0.023 | 0.794 ± 0.006 | **0.790** ± 0.009 | CNN-LSTM | CNN-LSTM +20.1 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 27.1 | 20.0 | **526.72 (72.9 %)** | **61.84 (72.9 %)** | **16.06 (72.9 %)** | **10.05 (72.9 %)** | **166.51 (72.9 %)** |
| | MLP | 42.7 | 31.2 | 829.05 (57.3 %) | 97.61 (57.2 %) | 25.58 (56.8 %) | 16.13 (56.5 %) | 262.30 (57.2 %) |
| | LSTM | 34.2 | 25.1 | 667.41 (65.6 %) | 81.23 (64.3 %) | 23.51 (60.3 %) | 15.93 (57.0 %) | 213.21 (65.2 %) |
| | CNN-LSTM | 33.6 | 24.7 | 653.97 (66.3 %) | 78.56 (65.5 %) | 21.90 (63.0 %) | 14.46 (60.9 %) | 208.12 (66.1 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 12.6 | 10.0 | **243.86 (87.4 %)** | **28.63 (87.4 %)** | **7.44 (87.4 %)** | **4.65 (87.4 %)** | **77.09 (87.4 %)** |
| | MLP | 16.6 | 13.0 | 323.08 (83.3 %) | 38.04 (83.3 %) | 9.98 (83.1 %) | 6.29 (83.0 %) | 102.22 (83.3 %) |
| | LSTM | 13.2 | 10.6 | 258.08 (86.7 %) | 31.51 (86.2 %) | 9.20 (84.5 %) | 6.27 (83.1 %) | 82.52 (86.5 %) |
| | CNN-LSTM | 13.2 | 10.5 | 256.41 (86.8 %) | 30.86 (86.5 %) | 8.65 (85.4 %) | 5.74 (84.5 %) | 81.65 (86.7 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 5.8 | 5.7 | 112.60 (94.2 %) | 13.22 (94.2 %) | 3.43 (94.2 %) | 2.15 (94.2 %) | 35.59 (94.2 %) |
| | MLP | 4.6 | 5.2 | 88.87 (95.4 %) | 10.48 (95.4 %) | **2.76 (95.3 %)** | **1.75 (95.3 %)** | 28.13 (95.4 %) |
| | LSTM | 4.2 | 4.9 | 82.57 (95.7 %) | 10.25 (95.5 %) | 3.13 (94.7 %) | 2.20 (94.1 %) | 26.54 (95.7 %) |
| | CNN-LSTM | 4.1 | 4.9 | **80.57 (95.8 %)** | **9.81 (95.7 %)** | 2.84 (95.2 %) | 1.93 (94.8 %) | **25.74 (95.8 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 25.1 | 34.8 ± 4.3 | 24.2 ± 7.8 | 19.8 ± 1.9 | CNN-LSTM |
| TEMPERATURE[degC] | 5 % | 10.3 | 8.3 ± 1.1 | 6.2 ± 0.6 | 5.8 ± 0.3 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 4.0 | 1.8 ± 0.1 | 1.8 ± 0.2 | 1.6 ± 0.1 | CNN-LSTM |
| HUMIDITY[%] | 2 % | 31.6 | 70.3 ± 3.0 | 57.1 ± 4.5 | 57.6 ± 2.9 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 20.9 | 34.2 ± 2.0 | 27.0 ± 2.0 | 27.0 ± 1.7 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 12.4 | 10.4 ± 0.3 | 9.3 ± 0.2 | 9.2 ± 0.1 | CNN-LSTM |
| Pressure[mbar] | 2 % | 3.7 | 5.1 ± 1.0 | 3.8 ± 0.3 | 3.6 ± 0.5 | CNN-LSTM |
| Pressure[mbar] | 5 % | 1.1 | 1.4 ± 0.2 | 1.2 ± 0.0 | 1.4 ± 0.4 | Persistence (send-on-delta) |
| Pressure[mbar] | 10 % | 0.4 | 0.5 ± 0.0 | 0.4 ± 0.0 | 0.6 ± 0.3 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 2 % | 48.3 | 60.7 ± 3.8 | 51.8 ± 2.5 | 53.3 ± 1.2 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 18.0 | 22.7 ± 2.5 | 18.5 ± 0.8 | 18.5 ± 0.4 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 6.4 | 5.6 ± 0.4 | 5.4 ± 0.3 | 5.2 ± 0.2 | CNN-LSTM |

## Jena Climate (DE), 20 min

Test: 4947 samples (1649 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 1.434 | 1.460 ± 0.068 | 1.182 ± 0.072 | **1.156** ± 0.048 | CNN-LSTM | CNN-LSTM +19.4 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.056 | 0.049 ± 0.001 | 0.047 ± 0.002 | **0.046** ± 0.001 | CNN-LSTM | CNN-LSTM +17.0 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 1.089 | 1.048 ± 0.043 | 0.953 ± 0.022 | **0.944** ± 0.018 | CNN-LSTM | CNN-LSTM +13.3 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 0.733 | 0.738 ± 0.027 | 0.708 ± 0.025 | **0.699** ± 0.014 | CNN-LSTM | CNN-LSTM +4.6 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 26.9 | 19.9 | **521.64 (73.1 %)** | **61.24 (73.1 %)** | **15.91 (73.1 %)** | **9.96 (73.1 %)** | **164.90 (73.1 %)** |
| | MLP | 39.0 | 28.5 | 757.54 (61.0 %) | 89.19 (60.8 %) | 23.37 (60.5 %) | 14.74 (60.2 %) | 239.67 (60.9 %) |
| | LSTM | 31.2 | 22.9 | 608.66 (68.6 %) | 74.08 (67.5 %) | 21.44 (63.8 %) | 14.53 (60.8 %) | 194.44 (68.3 %) |
| | CNN-LSTM | 31.1 | 22.8 | 604.71 (68.8 %) | 72.64 (68.1 %) | 20.25 (65.8 %) | 13.37 (63.9 %) | 192.44 (68.6 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 12.0 | 9.8 | **232.19 (88.0 %)** | **27.26 (88.0 %)** | **7.08 (88.0 %)** | **4.43 (88.0 %)** | **73.40 (88.0 %)** |
| | MLP | 15.5 | 12.2 | 301.28 (84.5 %) | 35.48 (84.4 %) | 9.31 (84.3 %) | 5.87 (84.2 %) | 95.33 (84.5 %) |
| | LSTM | 12.5 | 10.2 | 244.51 (87.4 %) | 29.87 (86.9 %) | 8.74 (85.2 %) | 5.96 (83.9 %) | 78.20 (87.3 %) |
| | CNN-LSTM | 12.5 | 10.2 | 242.98 (87.5 %) | 29.26 (87.2 %) | 8.22 (86.1 %) | 5.45 (85.3 %) | 77.38 (87.4 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 4.4 | 5.2 | 85.01 (95.6 %) | **9.98 (95.6 %)** | **2.59 (95.6 %)** | **1.62 (95.6 %)** | 26.87 (95.6 %) |
| | MLP | 4.9 | 5.4 | 95.38 (95.1 %) | 11.25 (95.1 %) | 2.96 (95.0 %) | 1.87 (94.9 %) | 30.19 (95.1 %) |
| | LSTM | 4.3 | 5.1 | 84.04 (95.7 %) | 10.45 (95.4 %) | 3.20 (94.6 %) | 2.25 (93.9 %) | 27.02 (95.6 %) |
| | CNN-LSTM | 4.3 | 5.0 | **83.03 (95.7 %)** | 10.11 (95.6 %) | 2.93 (95.0 %) | 1.99 (94.6 %) | **26.53 (95.7 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 11.8 | 21.5 ± 4.6 | 11.3 ± 1.7 | 10.7 ± 0.8 | CNN-LSTM |
| TEMPERATURE[degC] | 5 % | 3.9 | 4.1 ± 0.4 | 3.1 ± 0.3 | 3.0 ± 0.1 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 1.6 | 1.3 ± 0.1 | 1.0 ± 0.1 | 0.8 ± 0.1 | CNN-LSTM |
| HUMIDITY[%] | 2 % | 29.0 | 54.4 ± 6.1 | 42.2 ± 9.7 | 41.7 ± 4.5 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 12.6 | 17.9 ± 1.9 | 13.8 ± 1.7 | 13.4 ± 0.8 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 5.3 | 5.8 ± 0.2 | 4.9 ± 0.3 | 5.0 ± 0.3 | LSTM |
| Pressure[mbar] | 2 % | 7.0 | 10.0 ± 0.7 | 8.6 ± 0.5 | 8.4 ± 0.4 | Persistence (send-on-delta) |
| Pressure[mbar] | 5 % | 2.6 | 4.4 ± 0.4 | 3.9 ± 0.3 | 3.8 ± 0.3 | Persistence (send-on-delta) |
| Pressure[mbar] | 10 % | 1.0 | 1.3 ± 0.4 | 1.2 ± 0.1 | 1.2 ± 0.2 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 2 % | 59.8 | 70.2 ± 6.5 | 62.8 ± 2.4 | 63.5 ± 2.7 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 28.8 | 35.7 ± 5.9 | 29.3 ± 1.7 | 29.7 ± 1.4 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 9.6 | 11.2 ± 1.2 | 10.2 ± 0.5 | 10.0 ± 0.3 | Persistence (send-on-delta) |

## NREL SRRL BMS (Golden, US), 20 min

Test: 4937 samples (1645 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 2.881 | 2.160 ± 0.104 | **1.968** ± 0.054 | 2.041 ± 0.172 | LSTM | LSTM +31.7 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.093 | 0.081 ± 0.001 | 0.080 ± 0.001 | **0.079** ± 0.001 | CNN-LSTM | CNN-LSTM +15.6 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 1.321 | 1.091 ± 0.048 | 1.011 ± 0.038 | **0.963** ± 0.026 | CNN-LSTM | CNN-LSTM +27.1 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 1.747 | 1.611 ± 0.030 | **1.570** ± 0.026 | 1.585 ± 0.020 | LSTM | LSTM +10.1 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 32.8 | 23.8 | **636.56 (67.2 %)** | **74.74 (67.2 %)** | **19.41 (67.2 %)** | **12.15 (67.2 %)** | **201.24 (67.2 %)** |
| | MLP | 41.7 | 30.1 | 808.43 (58.3 %) | 95.18 (58.2 %) | 24.94 (57.8 %) | 15.72 (57.5 %) | 255.77 (58.3 %) |
| | LSTM | 36.1 | 26.1 | 702.91 (63.8 %) | 85.51 (62.5 %) | 24.72 (58.2 %) | 16.74 (54.8 %) | 224.53 (63.4 %) |
| | CNN-LSTM | 35.1 | 25.4 | 682.80 (64.8 %) | 82.00 (64.0 %) | 22.84 (61.4 %) | 15.08 (59.3 %) | 217.28 (64.6 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 14.7 | 11.3 | 284.73 (85.3 %) | **33.43 (85.3 %)** | **8.68 (85.3 %)** | **5.43 (85.3 %)** | 90.01 (85.3 %) |
| | MLP | 16.6 | 12.8 | 322.49 (83.4 %) | 37.97 (83.3 %) | 9.96 (83.2 %) | 6.28 (83.0 %) | 102.03 (83.4 %) |
| | LSTM | 14.4 | 11.2 | **280.68 (85.5 %)** | 34.24 (85.0 %) | 9.97 (83.1 %) | 6.79 (81.7 %) | **89.73 (85.4 %)** |
| | CNN-LSTM | 14.6 | 11.4 | 283.72 (85.4 %) | 34.13 (85.0 %) | 9.56 (83.8 %) | 6.33 (82.9 %) | 90.33 (85.3 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 1940.25 (0 %) | 227.80 (0 %) | 59.17 (0 %) | 37.03 (0 %) | 613.37 (0 %) |
| | Persistence (send-on-delta) | 5.8 | 5.8 | 111.91 (94.2 %) | 13.14 (94.2 %) | **3.41 (94.2 %)** | **2.14 (94.2 %)** | 35.38 (94.2 %) |
| | MLP | 5.9 | 5.9 | 114.72 (94.1 %) | 13.52 (94.1 %) | 3.55 (94.0 %) | 2.25 (93.9 %) | 36.31 (94.1 %) |
| | LSTM | 5.3 | 5.5 | **103.42 (94.7 %)** | **12.77 (94.4 %)** | 3.84 (93.5 %) | 2.67 (92.8 %) | **33.18 (94.6 %)** |
| | CNN-LSTM | 5.4 | 5.6 | 105.57 (94.6 %) | 12.80 (94.4 %) | 3.66 (93.8 %) | 2.46 (93.3 %) | 33.68 (94.5 %) |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 19.7 | 25.8 ± 2.5 | 20.3 ± 2.2 | 20.7 ± 3.2 | Persistence (send-on-delta) |
| TEMPERATURE[degC] | 5 % | 7.2 | 7.2 ± 0.9 | 5.7 ± 0.3 | 6.7 ± 1.1 | LSTM |
| TEMPERATURE[degC] | 10 % | 2.9 | 2.3 ± 0.5 | 1.8 ± 0.1 | 2.1 ± 0.5 | LSTM |
| HUMIDITY[%] | 2 % | 36.0 | 53.6 ± 4.6 | 46.3 ± 3.1 | 43.0 ± 2.5 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 15.2 | 19.1 ± 1.9 | 16.4 ± 0.6 | 15.4 ± 0.8 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 6.5 | 6.6 ± 0.3 | 6.3 ± 0.3 | 6.1 ± 0.2 | CNN-LSTM |
| Pressure[mbar] | 2 % | 12.6 | 16.5 ± 3.3 | 12.7 ± 3.1 | 10.3 ± 0.6 | CNN-LSTM |
| Pressure[mbar] | 5 % | 4.5 | 3.7 ± 0.2 | 3.5 ± 0.1 | 3.4 ± 0.2 | CNN-LSTM |
| Pressure[mbar] | 10 % | 1.7 | 1.5 ± 0.1 | 1.6 ± 0.1 | 1.6 ± 0.1 | MLP |
| WIND_SPEED[m1s] | 2 % | 62.8 | 70.7 ± 1.7 | 64.8 ± 0.5 | 66.4 ± 0.9 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 31.8 | 36.5 ± 2.0 | 32.1 ± 0.5 | 32.9 ± 0.9 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 12.0 | 13.2 ± 0.5 | 11.6 ± 0.2 | 11.9 ± 0.1 | LSTM |

## SOLETE (Risø, DK), 10 min

Test: 9872 samples (1645 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 1.336 | 0.916 ± 0.013 | **0.834** ± 0.019 | 0.864 ± 0.035 | LSTM | LSTM +37.6 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.063 | 0.050 ± 0.001 | **0.048** ± 0.001 | 0.048 ± 0.000 | LSTM | LSTM +24.7 % vs Persistence (send-on-delta) |
| Pressure[mbar] | **0.420** | 0.494 ± 0.071 | 0.422 ± 0.016 | 0.461 ± 0.020 | Persistence (send-on-delta) | LSTM -0.6 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 0.746 | 0.674 ± 0.013 | 0.661 ± 0.007 | **0.653** ± 0.010 | CNN-LSTM | CNN-LSTM +12.4 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 20.9 | 31.7 | **809.75 (79.1 %)** | **95.07 (79.1 %)** | **24.69 (79.1 %)** | **15.45 (79.1 %)** | **255.98 (79.1 %)** |
| | MLP | 33.0 | 48.9 | 1281.62 (67.0 %) | 150.90 (66.9 %) | 39.55 (66.6 %) | 24.94 (66.3 %) | 405.49 (66.9 %) |
| | LSTM | 26.6 | 39.8 | 1036.58 (73.3 %) | 126.25 (72.3 %) | 36.61 (69.1 %) | 24.84 (66.5 %) | 331.22 (73.0 %) |
| | CNN-LSTM | 26.9 | 40.2 | 1048.36 (73.0 %) | 125.99 (72.3 %) | 35.16 (70.3 %) | 23.24 (68.6 %) | 333.67 (72.8 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 8.7 | 15.2 | **336.28 (91.3 %)** | **39.48 (91.3 %)** | **10.25 (91.3 %)** | **6.42 (91.3 %)** | **106.31 (91.3 %)** |
| | MLP | 11.0 | 18.6 | 428.49 (89.0 %) | 50.47 (88.9 %) | 13.25 (88.8 %) | 8.36 (88.7 %) | 135.58 (88.9 %) |
| | LSTM | 9.4 | 16.3 | 366.31 (90.6 %) | 44.87 (90.2 %) | 13.22 (88.8 %) | 9.07 (87.8 %) | 117.25 (90.4 %) |
| | CNN-LSTM | 9.3 | 16.2 | 363.16 (90.6 %) | 43.81 (90.4 %) | 12.36 (89.6 %) | 8.23 (88.9 %) | 115.71 (90.6 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 3.6 | 9.1 | 140.43 (96.4 %) | 16.49 (96.4 %) | 4.28 (96.4 %) | 2.68 (96.4 %) | 44.39 (96.4 %) |
| | MLP | 3.2 | 8.9 | 123.59 (96.8 %) | 14.59 (96.8 %) | **3.85 (96.7 %)** | **2.45 (96.7 %)** | 39.13 (96.8 %) |
| | LSTM | 2.9 | 8.6 | 114.74 (97.0 %) | 14.46 (96.8 %) | 4.58 (96.1 %) | 3.28 (95.6 %) | 37.03 (97.0 %) |
| | CNN-LSTM | 2.9 | 8.5 | **113.81 (97.1 %)** | **13.98 (96.9 %)** | 4.15 (96.5 %) | 2.86 (96.1 %) | **36.46 (97.0 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 14.9 | 21.4 ± 2.2 | 13.4 ± 1.2 | 14.1 ± 2.2 | LSTM |
| TEMPERATURE[degC] | 5 % | 5.4 | 4.5 ± 0.1 | 3.9 ± 0.3 | 3.8 ± 0.2 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 2.5 | 1.6 ± 0.0 | 1.5 ± 0.2 | 1.5 ± 0.1 | LSTM |
| HUMIDITY[%] | 2 % | 21.4 | 55.1 ± 3.5 | 41.8 ± 5.5 | 43.7 ± 6.8 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 13.1 | 21.8 ± 1.8 | 17.5 ± 1.2 | 17.6 ± 0.9 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 7.1 | 6.3 ± 0.3 | 5.8 ± 0.2 | 5.7 ± 0.1 | CNN-LSTM |
| Pressure[mbar] | 2 % | 1.9 | 2.2 ± 0.3 | 1.9 ± 0.2 | 2.2 ± 0.2 | Persistence (send-on-delta) |
| Pressure[mbar] | 5 % | 0.6 | 0.9 ± 0.2 | 0.7 ± 0.1 | 0.8 ± 0.1 | Persistence (send-on-delta) |
| Pressure[mbar] | 10 % | 0.2 | 0.4 ± 0.1 | 0.2 ± 0.1 | 0.3 ± 0.0 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 2 % | 45.3 | 53.3 ± 2.9 | 49.3 ± 3.9 | 47.8 ± 2.1 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 15.6 | 16.8 ± 1.2 | 15.5 ± 0.5 | 15.2 ± 0.4 | CNN-LSTM |
| WIND_SPEED[m1s] | 10 % | 4.7 | 4.3 ± 0.2 | 4.2 ± 0.2 | 4.1 ± 0.3 | CNN-LSTM |

## Jena Climate (DE), 10 min

Test: 9894 samples (1649 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 0.858 | 0.865 ± 0.031 | **0.729** ± 0.044 | 0.744 ± 0.041 | LSTM | LSTM +15.0 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.035 | 0.034 ± 0.001 | 0.031 ± 0.001 | **0.031** ± 0.001 | CNN-LSTM | CNN-LSTM +13.1 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 0.596 | 0.588 ± 0.026 | 0.585 ± 0.018 | **0.569** ± 0.029 | CNN-LSTM | CNN-LSTM +4.6 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 0.654 | 0.636 ± 0.007 | **0.608** ± 0.004 | 0.611 ± 0.010 | LSTM | LSTM +7.0 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 22.0 | 33.4 | **852.46 (78.0 %)** | **100.08 (78.0 %)** | **26.00 (78.0 %)** | **16.27 (78.0 %)** | **269.49 (78.0 %)** |
| | MLP | 29.4 | 44.0 | 1143.07 (70.5 %) | 134.59 (70.5 %) | 35.28 (70.2 %) | 22.24 (70.0 %) | 361.66 (70.5 %) |
| | LSTM | 23.7 | 35.9 | 925.97 (76.1 %) | 112.82 (75.2 %) | 32.75 (72.3 %) | 22.24 (70.0 %) | 295.91 (75.9 %) |
| | CNN-LSTM | 24.9 | 37.6 | 970.70 (75.0 %) | 116.68 (74.4 %) | 32.59 (72.5 %) | 21.55 (70.9 %) | 308.97 (74.8 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 9.3 | 16.6 | **362.79 (90.7 %)** | **42.59 (90.7 %)** | **11.06 (90.7 %)** | **6.92 (90.7 %)** | **114.69 (90.7 %)** |
| | MLP | 10.8 | 18.5 | 417.90 (89.2 %) | 49.23 (89.2 %) | 12.92 (89.1 %) | 8.16 (89.0 %) | 132.24 (89.2 %) |
| | LSTM | 9.3 | 16.5 | 362.82 (90.7 %) | 44.49 (90.2 %) | 13.14 (88.9 %) | 9.03 (87.8 %) | 116.16 (90.5 %) |
| | CNN-LSTM | 9.5 | 16.8 | 369.84 (90.5 %) | 44.64 (90.2 %) | 12.61 (89.3 %) | 8.41 (88.6 %) | 117.86 (90.4 %) |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 3.3 | 9.1 | 127.47 (96.7 %) | 14.97 (96.7 %) | **3.89 (96.7 %)** | **2.43 (96.7 %)** | 40.30 (96.7 %) |
| | MLP | 3.3 | 9.1 | 126.87 (96.7 %) | 14.97 (96.7 %) | 3.96 (96.7 %) | 2.51 (96.6 %) | 40.17 (96.7 %) |
| | LSTM | 2.9 | 8.8 | 115.56 (97.0 %) | 14.57 (96.8 %) | 4.63 (96.1 %) | 3.32 (95.5 %) | 37.31 (97.0 %) |
| | CNN-LSTM | 2.9 | 8.7 | **113.26 (97.1 %)** | **13.93 (96.9 %)** | 4.14 (96.5 %) | 2.86 (96.1 %) | **36.29 (97.0 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 6.4 | 8.3 ± 0.3 | 5.7 ± 0.4 | 5.8 ± 0.5 | LSTM |
| TEMPERATURE[degC] | 5 % | 2.0 | 2.0 ± 0.1 | 1.6 ± 0.1 | 1.6 ± 0.2 | CNN-LSTM |
| TEMPERATURE[degC] | 10 % | 0.7 | 0.6 ± 0.0 | 0.5 ± 0.1 | 0.5 ± 0.1 | LSTM |
| HUMIDITY[%] | 2 % | 19.2 | 37.7 ± 3.9 | 23.8 ± 4.5 | 26.2 ± 8.8 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 7.1 | 8.9 ± 0.6 | 6.7 ± 0.2 | 6.8 ± 0.3 | LSTM |
| HUMIDITY[%] | 10 % | 2.9 | 2.9 ± 0.1 | 2.5 ± 0.1 | 2.4 ± 0.0 | CNN-LSTM |
| Pressure[mbar] | 2 % | 3.7 | 6.2 ± 0.3 | 6.1 ± 0.3 | 6.1 ± 0.5 | Persistence (send-on-delta) |
| Pressure[mbar] | 5 % | 1.3 | 3.1 ± 0.3 | 3.0 ± 0.3 | 3.2 ± 0.4 | Persistence (send-on-delta) |
| Pressure[mbar] | 10 % | 0.6 | 0.7 ± 0.1 | 0.6 ± 0.1 | 0.7 ± 0.2 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 2 % | 58.5 | 65.5 ± 1.8 | 59.4 ± 0.4 | 61.7 ± 1.1 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 27.0 | 29.0 ± 1.2 | 25.8 ± 0.2 | 26.4 ± 0.5 | LSTM |
| WIND_SPEED[m1s] | 10 % | 9.0 | 8.8 ± 0.3 | 8.2 ± 0.1 | 7.9 ± 0.3 | CNN-LSTM |

## NREL SRRL BMS (Golden, US), 10 min

Test: 9872 samples (1645 h).

**Forecasting accuracy** (open loop, MAE over 24 steps in the variable's unit; ± std over seeds):

| Variable | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | best model | best network vs strongest baseline (MAE, + = network better) |
|---|---:|---:|---:|---:|---|---:|
| TEMPERATURE[degC] | 1.732 | 1.422 ± 0.070 | **1.282** ± 0.033 | 1.329 ± 0.053 | LSTM | LSTM +26.0 % vs Persistence (send-on-delta) |
| HUMIDITY[%] | 0.058 | 0.055 ± 0.001 | 0.053 ± 0.001 | **0.052** ± 0.000 | CNN-LSTM | CNN-LSTM +10.4 % vs Persistence (send-on-delta) |
| Pressure[mbar] | 0.754 | 0.596 ± 0.043 | 0.548 ± 0.014 | **0.528** ± 0.021 | CNN-LSTM | CNN-LSTM +29.9 % vs Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 1.513 | 1.433 ± 0.032 | 1.422 ± 0.031 | **1.406** ± 0.021 | CNN-LSTM | CNN-LSTM +7.1 % vs Persistence (send-on-delta) |

**DPS messages and energy** (mean over the 4 common variables; mJ per variable-hour, saving vs periodic):

| ε | Model | Messages % | Re-plans / day | Wi-Fi | Wi-Fi fast | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 25.8 | 38.1 | **1001.08 (74.2 %)** | **117.53 (74.2 %)** | **30.53 (74.2 %)** | **19.11 (74.2 %)** | **316.47 (74.2 %)** |
| | MLP | 32.7 | 48.0 | 1268.66 (67.3 %) | 149.37 (67.2 %) | 39.15 (66.9 %) | 24.68 (66.7 %) | 401.38 (67.3 %) |
| | LSTM | 27.5 | 40.6 | 1071.67 (72.4 %) | 130.47 (71.4 %) | 37.78 (68.1 %) | 25.62 (65.4 %) | 342.39 (72.1 %) |
| | CNN-LSTM | 27.3 | 40.4 | 1063.49 (72.6 %) | 127.78 (72.0 %) | 35.64 (69.9 %) | 23.54 (68.2 %) | 338.46 (72.4 %) |
| 5 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 10.5 | 17.5 | 407.63 (89.5 %) | **47.86 (89.5 %)** | **12.43 (89.5 %)** | **7.78 (89.5 %)** | 128.86 (89.5 %) |
| | MLP | 12.1 | 20.1 | 471.41 (87.9 %) | 55.52 (87.8 %) | 14.57 (87.7 %) | 9.19 (87.6 %) | 149.16 (87.8 %) |
| | LSTM | 10.2 | 17.4 | **398.42 (89.7 %)** | 48.77 (89.3 %) | 14.34 (87.9 %) | 9.82 (86.7 %) | 127.49 (89.6 %) |
| | CNN-LSTM | 10.2 | 17.5 | 398.82 (89.7 %) | 48.09 (89.4 %) | 13.55 (88.5 %) | 9.02 (87.8 %) | **127.06 (89.6 %)** |
| 10 % | Periodic (no DPS) | 100.0 | 0 | 3880.50 (0 %) | 455.59 (0 %) | 118.33 (0 %) | 74.06 (0 %) | 1226.74 (0 %) |
| | Persistence (send-on-delta) | 3.9 | 9.6 | 149.47 (96.1 %) | 17.55 (96.1 %) | **4.56 (96.1 %)** | **2.85 (96.1 %)** | 47.25 (96.1 %) |
| | MLP | 3.9 | 9.7 | 151.00 (96.1 %) | 17.81 (96.1 %) | 4.70 (96.0 %) | 2.98 (96.0 %) | 47.80 (96.1 %) |
| | LSTM | 3.6 | 9.4 | 142.19 (96.3 %) | 17.76 (96.1 %) | 5.51 (95.3 %) | 3.90 (94.7 %) | 45.78 (96.3 %) |
| | CNN-LSTM | 3.6 | 9.3 | **139.13 (96.4 %)** | **17.01 (96.3 %)** | 4.98 (95.8 %) | 3.40 (95.4 %) | **44.50 (96.4 %)** |

**Messages % per variable** (anchored + re-basing; ± std over seeds):

| Variable | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM | fewest |
|---|---|---:|---:|---:|---:|---|
| TEMPERATURE[degC] | 2 % | 12.5 | 15.9 ± 2.0 | 12.4 ± 0.9 | 12.9 ± 0.5 | LSTM |
| TEMPERATURE[degC] | 5 % | 4.1 | 4.5 ± 0.3 | 3.1 ± 0.3 | 3.6 ± 0.2 | LSTM |
| TEMPERATURE[degC] | 10 % | 1.4 | 1.2 ± 0.2 | 0.9 ± 0.1 | 1.0 ± 0.1 | LSTM |
| HUMIDITY[%] | 2 % | 26.3 | 42.1 ± 1.9 | 32.3 ± 4.9 | 32.0 ± 2.0 | Persistence (send-on-delta) |
| HUMIDITY[%] | 5 % | 9.7 | 11.9 ± 1.0 | 9.8 ± 0.4 | 9.8 ± 0.3 | Persistence (send-on-delta) |
| HUMIDITY[%] | 10 % | 3.7 | 3.8 ± 0.1 | 3.5 ± 0.1 | 3.4 ± 0.1 | CNN-LSTM |
| Pressure[mbar] | 2 % | 6.9 | 6.7 ± 1.1 | 5.4 ± 0.3 | 5.0 ± 0.2 | CNN-LSTM |
| Pressure[mbar] | 5 % | 2.4 | 1.9 ± 0.2 | 1.8 ± 0.1 | 1.6 ± 0.1 | CNN-LSTM |
| Pressure[mbar] | 10 % | 0.9 | 0.8 ± 0.1 | 0.8 ± 0.0 | 0.8 ± 0.1 | CNN-LSTM |
| WIND_SPEED[m1s] | 2 % | 57.4 | 66.0 ± 1.4 | 59.8 ± 1.3 | 59.4 ± 0.9 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 5 % | 25.8 | 30.3 ± 0.9 | 26.1 ± 0.7 | 25.9 ± 0.4 | Persistence (send-on-delta) |
| WIND_SPEED[m1s] | 10 % | 9.4 | 9.8 ± 0.2 | 9.3 ± 0.1 | 9.1 ± 0.2 | CNN-LSTM |

## ESP32-S3 deployment (measured on the chip, firmware bench.cc, SOLETE hourly test replay)

ESP32-S3 at 240 MHz, ESP-NN, TFLite Micro int8; replay of 1646 test hours per variable. Every DPS run (5 variables x 3 architectures x 3 eps x hourly / anchored) and every node scenario reproduced the PC simulation exactly (messages, inferences and CRC-32 of every model output): 126 of 126 runs match (all_match = 1).

| Architecture | Model (flash) | Tensor arena | Heap per model | Interpreter init | Inference mean | min | max | MACs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 19.5 kB | 2.85 kB | 16.1 kB | 1.30 ms | 0.82 ms | 0.21 ms | 45.4 ms | 13312 |
| LSTM | 10.9 kB | 3.37 kB | 16.1 kB | 1.63 ms | 10.72 ms | 10.47 ms | 57.1 ms | 114432 |
| CNN-LSTM | 14.4 kB | 3.65 kB | 16.1 kB | 2.30 ms | 6.77 ms | 6.67 ms | 52.3 ms | 77376 |

Internal heap free after loading all 15 models: 73 kB (minimum 57 kB); at start 315 kB.

Deep-sleep cycles (1 s timer sleep):

| Hour type | Wake-up (deep sleep -> app) | Awake work | Wi-Fi IP | MQTT connected | PUBACK |
|---|---:|---:|---:|---:|---:|
| silent hour (compare with plan) | 547.8 ms | 0.13 ms | – | – | – |
| re-plan hour (TFLM init + 4 LSTM inferences) | 535.7 ms | 53.7 ms | – | – | – |
| message, default connect (DHCP, scan) | 539.3 ms | 2029 ms | 1922 ms | 1941 ms | 1948 ms |
| message, fast reconnect (static IP, stored channel/BSSID) | 527.7 ms | 281 ms | 205 ms | 223 ms | 229 ms |

Energy of one message used below: Wi-Fi 647 mJ (measured 1.95 s to PUBACK), Wi-Fi fast 76 mJ (0.23 s), BLE 19.72 mJ, LoRa SF7 12.34 mJ, LoRa SF12 204.5 mJ (datasheet currents; Wi-Fi with 5 % PA duty). Energy of one inference: LSTM 3.11 mJ, MLP 0.24 mJ, CNN-LSTM 1.96 mJ.

### Live deployment over Wi-Fi + MQTT

ESP32-S3 running the DPS node firmware (hourly DPS, int8 LSTM, ε = 10 %) on the SOLETE test split (250 ms per data hour), publishing over Wi-Fi to Mosquitto; dps_server.py reconstructs every hour from the same int8 models. [esp32s3] replay finished in 510 s

| Variable | Hours | Messages sent | Messages % | PC simulation | Reconstruction MAE | max error | ε | ε violations | buffer CRC ok / bad | Inference on chip | Energy saving (Wi-Fi, Wi-Fi fast) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| temp | 1646 | 162 | 9.8 | 162 | 1.811 degC | 3.826 | 3.828 | 0 | 69 / 0 | 11.3 ms | 89.6 % / 85.8 % |
| hum | 1646 | 315 | 19.1 | 315 | 0.026 % | 0.069 | 0.070 | 0 | 69 / 0 | 11.4 ms | 80.4 % / 76.5 % |
| pres | 1646 | 34 | 2.1 | 34 | 2.558 mbar | 6.445 | 6.455 | 0 | 69 / 0 | 11.7 ms | 97.4 % / 93.5 % |
| wind | 1646 | 150 | 9.1 | 150 | 0.591 m/s | 1.496 | 1.497 | 0 | 69 / 0 | 11.1 ms | 90.4 % / 86.6 % |
| ghi | 1646 | 290 | 17.6 | 290 | 0.019 kW/m2 | 0.077 | 0.078 | 0 | 69 / 0 | 11.4 ms | 81.9 % / 78.0 % |

Energy saving of the live run = 1 - (E_inf + messages/h * E_tx) / E_tx with the measured inference time and the measured Wi-Fi message time (vs sending every hour).

## Best-performing architecture per target

| Step | Dataset | Variable | lowest forecast MAE | fewest messages ε 2 % | ε 5 % | ε 10 % |
|---|---|---|---|---|---|---|
| hourly | SOLETE | TEMPERATURE[degC] | CNN-LSTM | Persistence (send-on-delta) | CNN-LSTM | CNN-LSTM |
| hourly | SOLETE | HUMIDITY[%] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| hourly | SOLETE | Pressure[mbar] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| hourly | SOLETE | WIND_SPEED[m1s] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| hourly | SOLETE | GHI[kW1m2] | CNN-LSTM | CNN-LSTM | MLP | MLP |
| hourly | Jena Climate | TEMPERATURE[degC] | CNN-LSTM | CNN-LSTM | LSTM | CNN-LSTM |
| hourly | Jena Climate | HUMIDITY[%] | CNN-LSTM | LSTM | LSTM | LSTM |
| hourly | Jena Climate | Pressure[mbar] | CNN-LSTM | CNN-LSTM | CNN-LSTM | CNN-LSTM |
| hourly | Jena Climate | WIND_SPEED[m1s] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| hourly | NREL SRRL BMS | TEMPERATURE[degC] | CNN-LSTM | LSTM | CNN-LSTM | LSTM |
| hourly | NREL SRRL BMS | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | LSTM | CNN-LSTM |
| hourly | NREL SRRL BMS | Pressure[mbar] | CNN-LSTM | CNN-LSTM | CNN-LSTM | CNN-LSTM |
| hourly | NREL SRRL BMS | WIND_SPEED[m1s] | MLP | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| hourly | NREL SRRL BMS | GHI[kW1m2] | CNN-LSTM | CNN-LSTM | CNN-LSTM | LSTM |
| 20 min | SOLETE | TEMPERATURE[degC] | CNN-LSTM | CNN-LSTM | CNN-LSTM | CNN-LSTM |
| 20 min | SOLETE | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| 20 min | SOLETE | Pressure[mbar] | CNN-LSTM | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) |
| 20 min | SOLETE | WIND_SPEED[m1s] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| 20 min | Jena Climate | TEMPERATURE[degC] | CNN-LSTM | CNN-LSTM | CNN-LSTM | CNN-LSTM |
| 20 min | Jena Climate | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| 20 min | Jena Climate | Pressure[mbar] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | Persistence (send-on-delta) |
| 20 min | Jena Climate | WIND_SPEED[m1s] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | Persistence (send-on-delta) |
| 20 min | NREL SRRL BMS | TEMPERATURE[degC] | LSTM | Persistence (send-on-delta) | LSTM | LSTM |
| 20 min | NREL SRRL BMS | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| 20 min | NREL SRRL BMS | Pressure[mbar] | CNN-LSTM | CNN-LSTM | CNN-LSTM | MLP |
| 20 min | NREL SRRL BMS | WIND_SPEED[m1s] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | LSTM |
| 10 min | SOLETE | TEMPERATURE[degC] | LSTM | LSTM | CNN-LSTM | LSTM |
| 10 min | SOLETE | HUMIDITY[%] | LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| 10 min | SOLETE | Pressure[mbar] | Persistence (send-on-delta) | Persistence (send-on-delta) | Persistence (send-on-delta) | Persistence (send-on-delta) |
| 10 min | SOLETE | WIND_SPEED[m1s] | CNN-LSTM | Persistence (send-on-delta) | CNN-LSTM | CNN-LSTM |
| 10 min | Jena Climate | TEMPERATURE[degC] | LSTM | LSTM | CNN-LSTM | LSTM |
| 10 min | Jena Climate | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | LSTM | CNN-LSTM |
| 10 min | Jena Climate | Pressure[mbar] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | Persistence (send-on-delta) |
| 10 min | Jena Climate | WIND_SPEED[m1s] | LSTM | Persistence (send-on-delta) | LSTM | CNN-LSTM |
| 10 min | NREL SRRL BMS | TEMPERATURE[degC] | LSTM | LSTM | LSTM | LSTM |
| 10 min | NREL SRRL BMS | HUMIDITY[%] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
| 10 min | NREL SRRL BMS | Pressure[mbar] | CNN-LSTM | CNN-LSTM | CNN-LSTM | CNN-LSTM |
| 10 min | NREL SRRL BMS | WIND_SPEED[m1s] | CNN-LSTM | Persistence (send-on-delta) | Persistence (send-on-delta) | CNN-LSTM |
