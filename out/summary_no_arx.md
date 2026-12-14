# DPS without AR-X: Persistence vs MLP / LSTM / CNN-LSTM (1 h, 20 min, 10 min)

Generated from out/[jena/|nrel/]dps_energy[_10min|_20min].json (dps_energy.py). TEST split, int8 networks (bit-exact with TFLM on the ESP32-S3), mean over 5 seeds and over temperature, humidity, pressure, wind speed. Saving = 1 - E / E_periodic (periodic = every sample sent); E = inferences * E_inf + messages * E_tx. Bold = best in row.

## Energy saving [%], Wi-Fi, mean over the 3 datasets

| Step | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM |
|---|---|---:|---:|---:|---:|
| 1 h | 2 % | **54.2** | 48.1 | 54.1 | 53.9 |
| 1 h | 5 % | 75.3 | 75.1 | 77.7 | **77.8** |
| 1 h | 10 % | 87.8 | 89.9 | 90.7 | **90.8** |
| 20 min | 2 % | **71.1** | 58.9 | 66.0 | 66.6 |
| 20 min | 5 % | **86.9** | 83.7 | 86.5 | 86.5 |
| 20 min | 10 % | 94.7 | 94.9 | **95.4** | **95.4** |
| 10 min | 2 % | **77.1** | 68.3 | 73.9 | 73.5 |
| 10 min | 5 % | **90.5** | 88.7 | 90.3 | 90.3 |
| 10 min | 10 % | 96.4 | 96.6 | 96.8 | **96.9** |

## Energy saving [%], LoRa SF7, mean over the 3 datasets

| Step | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM |
|---|---|---:|---:|---:|---:|
| 1 h | 2 % | **54.2** | 47.1 | 42.8 | 46.7 |
| 1 h | 5 % | **75.3** | 74.7 | 72.0 | 74.2 |
| 1 h | 10 % | 87.8 | **89.6** | 88.0 | 89.1 |
| 20 min | 2 % | **71.1** | 58.1 | 57.5 | 61.4 |
| 20 min | 5 % | **86.9** | 83.4 | 82.9 | 84.2 |
| 20 min | 10 % | **94.7** | **94.7** | 93.6 | 94.3 |
| 10 min | 2 % | **77.1** | 67.7 | 67.3 | 69.2 |
| 10 min | 5 % | **90.5** | 88.4 | 87.4 | 88.5 |
| 10 min | 10 % | **96.4** | **96.4** | 95.3 | 95.9 |

## Energy saving [%], Wi-Fi, per dataset

| Step | Dataset | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM |
|---|---|---|---:|---:|---:|---:|
| 1 h | SOLETE | 2 % | **57.4** | 40.6 | 49.8 | 49.3 |
| 1 h | SOLETE | 5 % | **76.0** | 71.0 | 75.5 | 75.9 |
| 1 h | SOLETE | 10 % | 87.2 | 88.4 | 90.2 | **90.6** |
| 1 h | Jena | 2 % | 54.9 | 56.5 | **59.6** | 59.5 |
| 1 h | Jena | 5 % | 76.3 | 79.2 | **80.7** | 80.6 |
| 1 h | Jena | 10 % | 88.6 | 91.6 | **91.9** | **91.9** |
| 1 h | NREL | 2 % | 50.4 | 47.3 | **53.0** | 52.7 |
| 1 h | NREL | 5 % | 73.6 | 75.2 | **76.8** | **76.8** |
| 1 h | NREL | 10 % | 87.6 | 89.5 | **90.0** | **90.0** |
| 20 min | SOLETE | 2 % | **72.9** | 57.3 | 65.6 | 66.3 |
| 20 min | SOLETE | 5 % | **87.4** | 83.3 | 86.7 | 86.8 |
| 20 min | SOLETE | 10 % | 94.2 | 95.4 | 95.7 | **95.8** |
| 20 min | Jena | 2 % | **73.1** | 61.0 | 68.6 | 68.8 |
| 20 min | Jena | 5 % | **88.0** | 84.5 | 87.4 | 87.5 |
| 20 min | Jena | 10 % | 95.6 | 95.1 | **95.7** | **95.7** |
| 20 min | NREL | 2 % | **67.2** | 58.3 | 63.8 | 64.8 |
| 20 min | NREL | 5 % | 85.3 | 83.4 | **85.5** | 85.4 |
| 20 min | NREL | 10 % | 94.2 | 94.1 | **94.7** | 94.6 |
| 10 min | SOLETE | 2 % | **79.1** | 67.0 | 73.3 | 73.0 |
| 10 min | SOLETE | 5 % | **91.3** | 89.0 | 90.6 | 90.6 |
| 10 min | SOLETE | 10 % | 96.4 | 96.8 | 97.0 | **97.1** |
| 10 min | Jena | 2 % | **78.0** | 70.5 | 76.1 | 75.0 |
| 10 min | Jena | 5 % | **90.7** | 89.2 | **90.7** | 90.5 |
| 10 min | Jena | 10 % | 96.7 | 96.7 | 97.0 | **97.1** |
| 10 min | NREL | 2 % | **74.2** | 67.3 | 72.4 | 72.6 |
| 10 min | NREL | 5 % | 89.5 | 87.9 | **89.7** | **89.7** |
| 10 min | NREL | 10 % | 96.1 | 96.1 | 96.3 | **96.4** |

## Energy saving [%], LoRa SF7, per dataset

| Step | Dataset | ε | Persistence (send-on-delta) | MLP | LSTM | CNN-LSTM |
|---|---|---|---:|---:|---:|---:|
| 1 h | SOLETE | 2 % | **57.4** | 39.5 | 37.4 | 41.4 |
| 1 h | SOLETE | 5 % | **76.0** | 70.5 | 69.3 | 72.1 |
| 1 h | SOLETE | 10 % | 87.2 | 88.1 | 87.4 | **88.9** |
| 1 h | Jena | 2 % | 54.9 | **55.6** | 49.7 | 53.2 |
| 1 h | Jena | 5 % | 76.3 | **78.8** | 75.7 | 77.5 |
| 1 h | Jena | 10 % | 88.6 | **91.4** | 89.5 | 90.4 |
| 1 h | NREL | 2 % | **50.4** | 46.3 | 41.4 | 45.3 |
| 1 h | NREL | 5 % | 73.6 | **74.7** | 71.0 | 73.1 |
| 1 h | NREL | 10 % | 87.6 | **89.3** | 87.1 | 88.2 |
| 20 min | SOLETE | 2 % | **72.9** | 56.5 | 57.0 | 60.9 |
| 20 min | SOLETE | 5 % | **87.4** | 83.0 | 83.1 | 84.5 |
| 20 min | SOLETE | 10 % | 94.2 | **95.3** | 94.1 | 94.8 |
| 20 min | Jena | 2 % | **73.1** | 60.2 | 60.8 | 63.9 |
| 20 min | Jena | 5 % | **88.0** | 84.2 | 83.9 | 85.3 |
| 20 min | Jena | 10 % | **95.6** | 94.9 | 93.9 | 94.6 |
| 20 min | NREL | 2 % | **67.2** | 57.5 | 54.8 | 59.3 |
| 20 min | NREL | 5 % | **85.3** | 83.0 | 81.7 | 82.9 |
| 20 min | NREL | 10 % | **94.2** | 93.9 | 92.8 | 93.3 |
| 10 min | SOLETE | 2 % | **79.1** | 66.3 | 66.5 | 68.6 |
| 10 min | SOLETE | 5 % | **91.3** | 88.7 | 87.8 | 88.9 |
| 10 min | SOLETE | 10 % | 96.4 | **96.7** | 95.6 | 96.1 |
| 10 min | Jena | 2 % | **78.0** | 70.0 | 70.0 | 70.9 |
| 10 min | Jena | 5 % | **90.7** | 89.0 | 87.8 | 88.6 |
| 10 min | Jena | 10 % | **96.7** | 96.6 | 95.5 | 96.1 |
| 10 min | NREL | 2 % | **74.2** | 66.7 | 65.4 | 68.2 |
| 10 min | NREL | 5 % | **89.5** | 87.6 | 86.7 | 87.8 |
| 10 min | NREL | 10 % | **96.1** | 96.0 | 94.7 | 95.4 |

## Forecast accuracy: MAE reduction vs persistence [%] (mean over the 4 variables; + = network better)

| Step | Dataset | MLP | LSTM | CNN-LSTM |
|---|---|---:|---:|---:|
| 1 h | SOLETE | 26.0 | 30.8 | 30.4 |
| 1 h | Jena | 29.6 | 31.4 | 31.6 |
| 1 h | NREL | 24.3 | 26.5 | 26.8 |
| 20 min | SOLETE | 22.9 | 29.0 | 30.2 |
| 20 min | Jena | 3.4 | 12.5 | 13.6 |
| 20 min | NREL | 15.9 | 20.0 | 20.3 |
| 10 min | SOLETE | 11.3 | 18.3 | 15.6 |
| 10 min | Jena | 2.0 | 9.1 | 9.4 |
| 10 min | NREL | 12.7 | 17.3 | 17.7 |

## Findings

1. Networks always forecast better than persistence, but the margin shrinks with a shorter step (~30 % at 1 h, ~10-18 % at 10 min).
2. Better MAE does not mean fewer messages: at ε = 2 % persistence needs the fewest messages at every step.
3. Networks pay off at 1 h and ε ≥ 5 % on Wi-Fi (LSTM / CNN-LSTM +2-3 points); at 20 / 10 min only at ε = 10 %, by < 1 point.
4. On LoRa SF7 the inference cost cancels the gain; the only exception is 1 h, ε = 10 % (MLP 89.6 % vs 87.8 %).
5. CNN-LSTM is the best network: LSTM accuracy at ~60 % of its inference cost (6.8 ms vs 10.7 ms).
