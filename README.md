# ESP32 DPS: LSTM vs MLP for forecasting environmental variables

A comparison of small neural networks (MLP and LSTM, int8 TFLite for the ESP32) for a **Dual Prediction Scheme (DPS)**.
The sensor and the receiver run the same model. The sensor sends a measurement only when the forecast differs from the measured value by more than ε.
The goal is as few transmissions as possible with a guaranteed accuracy of ±ε.

- **Data:** SOLETE (DTU Risø, [doi:10.11583/DTU.17040767](https://doi.org/10.11583/DTU.17040767)), hourly,
  `SOLETE_Pombo_60min.h5`. The script downloads it into `data/` on the first run (the folder is in `.gitignore`, the md5 is checked).
  Pressure is taken from version **v2** and the other variables from **v3**, because in v3 the pressure is almost always exactly 1000 mbar.
  Chronological 70 / 15 / 15 % split.
  Model selection and int8 calibration use only train/val; the test part is used only for checking.
- **Variables:** temperature, humidity, pressure, wind speed, GHI.
- **Pressure cleaning (v2):** placeholder values of 1000 / 2000 / 3000 mbar (an outage, or an outage with a +1000 shift at midnight),
  the neighbouring hours (an hourly mean mixed with a placeholder value) and 1 h spikes of more than 3 mbar from a rolling 5 h median are
  replaced by linear interpolation. This fills about 24 % of the hours, mainly in the training part (Aug 2018 – Mar 2019, about 6–8 h a day).
- **Models:** 24 h of history → 24 h forecast. MLP (7–13k parameters) and LSTM (32 hidden units, 5–6k parameters), torch → int8 TFLite.
- **Baselines:** persistence, seasonal persistence (24 h), climatology (only with the clock).
- **ε:** 2 / 5 / 10 % of the variable's range (0.1th–99.9th percentile of the training part).

## Running

```
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4           # without the clock
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4 --clock   # with the clock
```

- `--data <file>`: optionally a local file instead of the download (used for all variables).
- `compare_models.py`: downloads and prepares the data, trains (torch, GPU if available), exports to ONNX, float evaluation, summary.
- `tf_convert.py`: runs as a separate process. Builds the f32/int8 TFLite models (MLP via onnx2tf, LSTM via tf_keras so that a fused
  `UNIDIRECTIONAL_SEQUENCE_LSTM` is produced) and evaluates them.
- `--clock`: the input also contains sin/cos of the hour of day and the day of year. The sensor has to know the timestamp.
- Outputs go to `out/{clock,noclock}/<VARIABLE>/seedN/` and the summary to the end of the log
  (`out_env_clock.log`, `out_env_noclock.log`).

Environment: Python 3.13, torch 2.15 (CPU is enough), `pip install "onnx2tf[tensorflow]==2.6.9" onnx_graphsurgeon pandas tables paho-mqtt`
(onnx2tf pins TF 2.21 + tf_keras, numpy 2.2.6, protobuf 7 by itself). Originally Python 3.12, torch 2.15 (cu132), TF 2.19.1.

## Results (with the clock, int8, mean of 5 seeds, ε = 10 %)

tx % = share of hours in which the sensor transmits (lower is better). Logs: `out_env4_clock.log`, `out_pressure_clock.log`
(Python 3.13, torch 2.15 CPU, TF 2.21, onnx2tf 2.6.9).

| variable | best baseline | MLP | LSTM | | baseline TEST | MLP TEST | LSTM TEST |
|---|---|---|---|---|---|---|---|
| Temperature | persistence 10.1 | 10.5 | **6.6** | | 10.3 | 14.3 | **9.4** |
| Humidity | persistence **27.0** | 35.3 | 30.4 | | 28.0 | 29.6 | **24.7** |
| Pressure | persistence **2.0** | 5.4 | 4.7 | | **1.2** | 8.3 | 4.8 |
| Wind | persistence **13.3** | 18.1 | 15.6 | | 11.5 | 15.2 | **11.3** |
| GHI | seasonal 24 h 32.2 | **22.5** | 23.3 | | 29.8 | **18.7** | 19.6 |
| **mean** | 16.9 | 18.4 | **16.1** | | 16.2 | 17.2 | **14.0** |

(the first three columns are VAL and are used for selection; TEST is only for checking)

**Conclusion:**
- The LSTM with the clock is the best overall and better than the MLP for every variable except GHI. It takes 10.9 kB (int8)
  and about 114k MACs per forecast.
- Persistence clearly wins for pressure: pressure changes slowly, and a model trained for a 24 h horizon
  has a larger error at h = 1 (MAE at h = 1: LSTM 0.57 mbar, persistence 0.30 mbar).
- For humidity and wind, persistence is better on VAL and the LSTM on TEST. The difference is within the spread between seeds.
- Compared with the previous (GPU) run, the numbers differ by 0.4–3.4 points, which is within the spread between seeds.

Next step: residual output (forecasting the change from the last value) + scheduled sampling (training consistent with the DPS).

## 48 h history: MLP vs LSTM vs CNN-LSTM (with the clock, int8, 5 seeds, ε = 10 %)

`compare_models.py --seeds 0 1 2 3 4 --clock --hist 48` → `out_L48_clock.log`, outputs in `out/clock_L48/`
(GPU RTX 3060, about 30 min). CNN-LSTM = Conv1d (16 channels, k = 3, stride 2 → 24 steps) + ReLU before the LSTM(32).
Baselines: persistence, seasonal persistence (24 h) and climatology; the best one is chosen on VAL.

| variable | best baseline (VAL) | base | MLP | LSTM | CNN-LSTM | | base TEST | MLP TEST | LSTM TEST | CNN-LSTM TEST |
|---|---|---|---|---|---|---|---|---|---|---|
| Temperature | persistence | 10.1 | 9.8 | **7.0** | 8.3 | | **10.3** | 13.9 | 13.3 | 11.8 |
| Humidity | persistence | **27.0** | 35.1 | 29.5 | 30.4 | | 28.0 | 29.1 | **25.2** | 26.0 |
| Pressure | persistence | **2.0** | 8.0 | 5.9 | 8.0 | | **1.2** | 11.6 | 2.7 | 6.8 |
| Wind | persistence | **13.3** | 21.2 | 15.8 | 17.0 | | **11.5** | 15.7 | 12.3 | 13.1 |
| GHI | seasonal 24 h | 32.2 | 22.7 | 23.2 | **22.3** | | 29.8 | 19.3 | 19.1 | **18.6** |
| **mean** | | 16.9 | 19.4 | **16.3** | 17.2 | | 16.2 | 17.9 | **14.5** | 15.3 |

| model (L = 48) | parameters | MACs / forecast | int8 |
|---|---|---|---|
| MLP | 21 144 | 21 k | 27.0 kB |
| LSTM | 5 784 | 228 k | 10.9 kB |
| CNN-LSTM | 7 448 | 154 k | 14.4 kB |

**Statistics** (log, "paired tests" sections): Wilcoxon over seeds (with n = 5 the smallest possible p is 0.0625, so
on its own it is never significant) and a 24 h moving-block bootstrap over hours of the mean tx indicator (it captures
only the variability over hours, not over seeds). At ε = 10 %:
- **LSTM < MLP** for temperature, humidity, pressure and wind on both VAL and TEST (mostly in 5/5 or 4/5 seeds, bootstrap
  p < 0.001, except temperature on TEST). For GHI the three models are the same.
- **CNN-LSTM vs LSTM:** on VAL the CNN-LSTM is worse for temperature, pressure and wind (+0.8 to +4 points), on TEST it is
  worse for pressure and wind and better for temperature (−1.5 points). For GHI and humidity the difference is not significant.
  It needs 1/3 fewer MACs than the LSTM but the model is 1/3 larger.
- **Network vs baseline:** a clear win only for GHI (−9 to −11 points against seasonal persistence, 5/5 seeds).
  For temperature the LSTM is better on VAL (−3.1 points, 5/5 seeds) but worse on TEST (+3.0 points). For humidity
  persistence is better on VAL and the LSTM on TEST. For pressure and wind persistence is better.

**48 h vs 24 h:** the longer history did not help. The LSTM averages 16.3 / 14.5 % (VAL / TEST) against 16.1 / 14.0 %
with 24 h, and the MLP got worse (18.4 → 19.4 % VAL) because it has 2× more parameters. The LSTM compute doubles
(114k → 228k MACs).

## Live demo: ESP32-S3 → MQTT → server (SOLETE replay)

The ESP32-S3 replays the TEST part of SOLETE (24 h warm-up + 1646 h). For every data hour it runs the int8 LSTM (with the clock)
for each variable and sends the measurement over MQTT only when the forecast differs by more than ε. The server
(`dps_server.py`) runs the same models and fills in the missing hours with the forecast.

- The shared history buffer is kept in the int8 domain of the model on both sides. All float ↔ int8 conversions go through
  the tables from `dps_live.py`, so the sensor and the server are bit-exact. This is checked with a CRC of the buffer
  (`sync` message every 24 h).
- The server does not run the model with desktop TFLite but with `tflm_int8.py`, a bit-exact numpy port of the
  TFLite Micro int8 kernels (LSTM 8x8→16, FC, STRIDED_SLICE). Desktop TFLite has a different integer LSTM kernel
  (different sigmoid/tanh, different rescaling, h is reset to 0 instead of the zero point) and at h = 1 it differs from the ESP32
  in about 1/4 of the windows, which would break the synchronisation. `sensor_sim.py --backend tflite` keeps it for comparison.
- Self-test: `export_firmware.py` bundles 64 golden windows with every model (48 from the replay + 16 random)
  together with the expected int8 outputs from `tflm_int8.py`. The ESP32 recomputes them after start-up and the server prints the
  result (`<var>/selftest`). In addition, it recomputes **all 1646 replay hours** (h = 1) on the buffer trajectory of the Python sensor
  (`rp_buf`, `rp_qo`), so a rare 1 LSB difference cannot hide between the golden windows. If something does not match,
  CRC errors can be expected during the replay as well.
- The transmission decision is made in float64 on both sides through the same `val[256]` table (int8 forecast →
  value). Originally the ESP32 computed with `float` constants and Python in float32 (NEP 50), which could diverge
  in borderline hours.
- The server also knows the true values (it is a replay), so it verifies that the reconstruction error never exceeds ε.
- The model for each variable = the seed with the lowest VAL int8 tx at ε = 10 %.
- The server has to be started before the ESP32: without the `start` message it ignores all other messages.

### Result of the run on the ESP32-S3 (ε = 10 %, ESP-NN enabled, 240 MHz, broker test.mosquitto.org)

Self-test: 64 golden windows × 24 outputs + 1646 replay hours, all bit-exact with `tflm_int8.py`
for all five models. The transmission counts are exactly the same as with `sensor_sim.py --offline`.

| variable | tx | tx % | MAE | max error | ε | violations | sync OK/bad | inference mean / max |
|---|---|---|---|---|---|---|---|---|
| temperature | 136 | 8.3 | 1.791 °C | 3.807 | 3.828 | 0 | 69/0 | 11.6 / 28.9 ms |
| humidity | 315 | 19.1 | 0.025 | 0.070 | 0.070 | 0 | 69/0 | 11.2 / 28.9 ms |
| pressure | 49 | 3.0 | 3.268 mbar | 6.455 | 6.455 | 0 | 69/0 | 11.4 / 27.6 ms |
| wind | 164 | 10.0 | 0.593 m/s | 1.493 | 1.497 | 0 | 69/0 | 11.0 / 26.2 ms |
| GHI | 309 | 18.8 | 0.019 kW/m² | 0.077 | 0.078 | 0 | 69/0 | 11.1 / 23.9 ms |

Arena 3448 B per model, model 11.1 kB. Output: `out/live.sqlite`.

| file | what it does |
|---|---|
| `dps_live.py` | shared core: loading the int8 model, quantisation tables, replay data, sensor logic |
| `tflm_int8.py` | numpy port of the TFLite Micro int8 kernels (bit-exact with the ESP32), no dependency on TF |
| `sensor_sim.py` | Python stand-in for the ESP32 (`--offline` = only counts the transmissions) |
| `dps_server.py` | MQTT receiver, reconstruction, ε and CRC checks, output to `out/live.sqlite` |
| `export_firmware.py` | generates `firmware/main/dps_data.{h,cc}` (models, tables, replay data, self-test vectors) |
| `firmware/` | ESP-IDF 6 project (TFLite Micro, Wi-Fi, MQTT) |
| `mosquitto.conf` | broker listening on the network (for the ESP32) |
| `energy_model.py` | DPS energy model (ESP32-S3 / SX1262 datasheets): Wi-Fi, BLE, LoRa → `out/energy.json` |

Procedure:

```
# 1. models (with the clock) and data for the firmware
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4 --clock
.venv\Scripts\python export_firmware.py

# 2. broker (the Mosquitto service listens only on localhost -> stop it and start it with the network config,
#    allow TCP 1883 in the Windows firewall)
"C:\Program Files\mosquitto\mosquitto.exe" -c mosquitto.conf -v

# 3. server
.venv\Scripts\python dps_server.py

# 4a. without hardware: sensor emulator
.venv\Scripts\python sensor_sim.py --hour-ms 50

# 4b. ESP32-S3 (ESP-IDF 6.0 PowerShell): Wi-Fi, broker IP and ε in menuconfig -> "DPS sensor"
cd firmware
idf.py set-target esp32s3
idf.py menuconfig
idf.py -p COM36 flash monitor
```

## Energy model: does inference on the sensor pay off?

`energy_model.py` → `out/energy.json`, `out/energy_model.log`. The currents are **from datasheets**, not measured:
ESP32-S3 Datasheet v2.2, Section 5.6, Tables 5-7 to 5-10 (3.3 V, 25 °C), and SX1261/2 Data Sheet Rev. 1.2,
Tables 3-5 and 3-6, Time-on-Air according to Section 6.1.4. Only the duration of the int8 LSTM inference on the ESP32-S3 is measured
(11.0 ms at 240 MHz with ESP-NN).

In every scheme the sensor wakes up from deep sleep once an hour and takes a measurement. This part is the same everywhere,
so the model leaves it out. Only the following differs:

- without DPS (periodic): `E = E_tx`
- DPS with a model: `E = E_inf + p · E_tx`, where `p` is the share of hours with a transmission
- DPS with persistence: `E = p_pers · E_tx` (no inference)

The LSTM therefore pays off against persistence only if it saves at least `E_inf / E_tx` transmissions.

| event | assumption | energy |
|---|---|---|
| LSTM inference | 11.0 ms × 87.9 mA (240 MHz, 1 core, 128-bit, Typ2) | 3.19 mJ |
| MLP inference | 1.28 ms (**estimate** from MACs, the MLP is not in the firmware) | 0.37 mJ |
| Wi-Fi message | connection from deep sleep 1.5 s (0.5–3 s): 95 % RX 88 mA, 5 % TX 340 mA | 498 mJ (166–996) |
| BLE message | stack start 0.1 s (0.03–0.3) at 54.6 mA + 3× advertising on 3 channels, TX 0 dBm 176 mA | 19.7 mJ (7.1–55.8) |
| LoRaWAN SF7 | 17 B, ToA 51.5 ms × 45 mA (+14 dBm), RX1/RX2 windows, ESP32 in light sleep | 12.3 mJ |
| LoRaWAN SF12 | 17 B, ToA 1319 ms × 45 mA, RX1/RX2 windows | 204 mJ |

The Wi-Fi connection time and the BLE stack start-up time are not in the datasheet; they are assumptions with a range. For Wi-Fi
there is support in an ESP32-S3 log: from authentication to IP assignment (WPA2, DHCP) it took 1.16 s.

**Minimum reduction of transmissions at which the LSTM pays off against persistence:** Wi-Fi 0.64 pp (0.32–1.92),
LoRa SF12 1.6 pp, BLE 16 pp (5.7–45), LoRa SF7 26 pp. With an expensive radio the inference is negligible.
With a cheap radio one inference costs a quarter to a sixth of a transmission.

**Per variable** (TEST, int8, mean of 5 seeds; "+" means that the LSTM uses less energy than
persistence; order ε = 2 / 5 / 10 %):

| variable | Wi-Fi | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---|---|---|
| temperature | − − + | − − − | − − − | − − − |
| humidity | − − + | − − − | − − − | − − + |
| pressure | − − − | − − − | − − − | − − − |
| wind | − − − | − − − | − − − | − − − |
| GHI | − + + | − − + | − − − | − + + |

**Node with 5 variables** (one packet per hour with the values that have to be sent; TEST replay 1646 h,
deployed int8 LSTM bit-exact with the ESP32, 5 inferences per hour). Values are in mJ per hour:

| ε | scheme | hours with a packet | Wi-Fi | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---|---|---|---|---|
| 10 % | periodic | 100 % | 498.0 | 19.9 | 13.1 | 204.5 |
| 10 % | persistence | 61.1 % | 304.1 | 12.1 | 7.5 | 124.8 |
| 10 % | LSTM | 44.5 % | **237.7** | 24.7 | 21.5 | **107.0** |
| 5 % | persistence | 79.8 % | 397.5 | 15.8 | 9.9 | 163.2 |
| 5 % | LSTM | 79.8 % | 413.2 | 31.7 | 25.8 | 179.1 |
| 2 % | persistence | 93.9 % | 467.7 | 18.6 | 11.6 | 192.0 |
| 2 % | LSTM | 98.1 % | 504.6 | 35.4 | 28.1 | 216.6 |

For comparison: deep sleep of the ESP32-S3 alone (7 µA) costs 83.2 mJ/h. This base is not in the table
and is higher on a real board (regulator, sensor).

Conclusions:

- A DPS with the LSTM pays off in energy only with an expensive transmission (Wi-Fi with connecting from deep sleep, LoRa SF12) and at
  ε = 10 %. The node then uses 52 % less energy than with periodic reporting over Wi-Fi and 22 % less than
  a DPS with persistence (with LoRa SF12, 48 % and 14 %).
- With BLE and LoRa SF7, 5 inferences per hour (16 mJ) cost more than the DPS saves. The LSTM is then worse even
  than periodic reporting, and persistence without a model is better.
- At ε = 2 % and 5 %, at least one of the five variables of the node is outside the tolerance almost every hour. The number
  of packets therefore drops only a little and the DPS saves almost nothing.
- With a permanent Wi-Fi connection (modem sleep, as in the firmware now) one packet is cheap and the consumption
  is determined by keeping the connection. A DPS makes sense only with a radio that is switched off between transmissions.
- A cheaper model (MLP, an estimated 0.37 mJ) moves the threshold down considerably. With cheap radios the cost of inference
  therefore matters more than how many percent fewer transmissions are sent.

Limitations: the currents are typical datasheet values, not measurements of the board. The re-initialisation of
TFLM after wake-up (`AllocateTensors`), the sensor measurement, regulator losses and retransmissions
after a lost packet are not considered.

## Long horizon: anchored DPS and benchmark on the ESP32-S3

**Anchored (plan-based) DPS:** after every transmission both sides compute the whole 24 h plan once. In the following hours
the sensor only compares the measurement with `plan[k]`, which is the direct forecast k+1 hours ahead, exactly as the model
was trained. When ε is exceeded, it transmits the measurement and both sides compute a new plan. After 24 silent hours the
plan is recomputed without a transmission. Inference therefore runs only on events.

At the node level (one MQTT message per hour) there are two modes:
- **independent:** the message carries only the variables outside ε,
- **piggyback:** the message carries all variables and all of them are anchored on true values.

A further baseline is a **linear AR-X** (ridge, direct 24 h output, the same inputs as the networks).

| script | what it does |
|---|---|
| `long_horizon.py` | forecasting (MAE by h, block bootstrap), hourly vs anchored DPS, nodes with 4 / 5 variables → `out/long_horizon.json` |
| `export_bench.py` | int8 LSTM + MLP and the expected results (counts, CRC of all outputs) → `firmware/main/dps_bench.{h,cc}` |
| `firmware/main/bench.cc` | on-chip benchmark (`CONFIG_DPS_BENCH`): replay of all experiments, latency, init, memory, deep-sleep cycles, Wi-Fi + MQTT message |
| `bench_capture.py` | captures the benchmark output → `out/esp32_bench.json` |
| `energy_model.py --reference-only` | energy of the reference node (SHT40, LPS22HB, BH1750, Wi-Fi + MQTT) from the measured times → `out/energy_reference.json` |
| `make_tables.py` | all tables of the chapter → `out/chapter_tables.md` |
| `chapter/experimental_validation.md` | chapter draft (EN) |

```
.venv\Scripts\python long_horizon.py
.venv\Scripts\python export_bench.py
cd firmware
# sdkconfig.bench = sdkconfig + CONFIG_DPS_BENCH=y (task watchdog disabled);
# sdkconfig.bench2 = fast boot (SKIP_VALIDATE_IN_DEEP_SLEEP, no logs) + CONFIG_DPS_BENCH_SKIP_REPLAY=y
idf.py -B build_bench -D SDKCONFIG=sdkconfig.bench -p COM36 build flash
C:\Espressif\tools\python\v6.0.2\venv\Scripts\python.exe ..\bench_capture.py --port COM36
cd ..
.venv\Scripts\python energy_model.py --reference-only
.venv\Scripts\python make_tables.py
```

Result on the ESP32-S3:
- **Bit-exactness:** 96 / 96 runs (5 variables × LSTM/MLP × 3 ε × 2 modes + 36 node scenarios) are bit-exact
  with `long_horizon.py`.
- **Latency and initialisation:** LSTM 10.55 ms, MLP 0.79 ms; init (AllocateTensors) 1.6 / 1.4 ms.
- **Wake-up from deep sleep:** 498 ms (default boot), 42.6 ms (fast boot).
- **MQTT message from deep sleep:** 1.79 s (median over a hotspot).
- **Node with 4 variables, ε = 10 %, anchored LSTM + piggyback:**
  - 33.5 % of hours with a message (−66.5 % compared with periodic reporting),
  - energy −55.9 % compared with periodic reporting and −30.8 % compared with a DPS with persistence.
- **Linear AR-X** is more accurate than the networks for temperature and pressure. At the node level the difference between
  the LSTM, the MLP and AR-X is ≤ 1.3 pp.
