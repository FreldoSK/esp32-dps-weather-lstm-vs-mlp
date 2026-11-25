# Experimental validation of the embedded implementation (draft)

All numbers below come from `out/chapter_tables.md`, which `make_tables.py` generates from the experiment
outputs (`long_horizon.py`, the on-device benchmark `bench_capture.py`, `idf.py size`, `energy_model.py`).
Re-running these scripts reproduces every value.

## 1 Experimental setup

**Data.** SOLETE weather station (DTU Risø), hourly. Chronological split 70/15/15 %. The test period
contains 1646 h. Targets: air temperature, relative humidity, pressure, wind speed and global horizontal
irradiance (GHI). Model selection and int8 calibration use only the training and validation data.

**Models.** Each model receives 24 h of history plus sin/cos of hour and day of year, and outputs a direct
24 h forecast (multi-output).
- LSTM: 32 units, 5.8 k parameters, 114 k MAC.
- MLP: 2 × 64 units, 13 k MAC.
- Both are trained in PyTorch and converted to full-integer int8 TFLite.
- Baselines: persistence, seasonal persistence (24 h), climatology, and a linear AR-X model (ridge
  regression, direct multi-output, same inputs as the networks, 2.9 k MAC). The linear AR-X model is the
  strongest baseline.
- Networks: 5 seeds each. The *deployed* seed per target is the one with the fewest validation
  transmissions.

**Dual Prediction Scheme (DPS).** Sensor and sink run the identical int8 model on an identical int8
history buffer. The sensor transmits only when |y − ŷ| > ε, with ε = 2, 5 and 10 % of the variable's range.
The reconstruction error at the sink is therefore bounded by ε by construction, and no violation occurred
in any run.

We compare two ways of using the forecaster:

- **Hourly DPS:** the model runs every hour and only its h = 1 output is used. During silent hours its own
  predictions are fed back, so the model is in effect applied recursively.
- **Anchored (long-horizon) DPS, proposed:** after each transmission, both sides compute the full 24 h
  forecast once and store it as the *plan*.
  - In the following hours the sensor only compares the measurement with plan[k], which is the model's
    direct (k+1)-step forecast, exactly as trained.
  - On a violation, the sensor transmits and both sides re-plan.
  - After 24 silent hours, both sides re-plan deterministically without any transmission.
  - Inference therefore runs only on events, not every hour.
- **Node level:** one node with four sensors sends one MQTT message per hour.
  - *Independent:* the message carries the variables outside ε.
  - *Piggyback:* whenever any variable is outside ε, the message carries all four. The radio cost is the
    same, and all four variables re-anchor on true values.

**Bit-exactness.** The sink runs a numpy port of the TFLite Micro int8 kernels (`tflm_int8.py`). Every
float↔int8 step uses shared lookup tables, so sensor and sink cannot diverge.

**Hardware.**
- MCU: ESP32-S3-DevKitC-1 v1.1 at 240 MHz, TFLite Micro with ESP-NN.
- Radio: 2.4 GHz Wi-Fi with MQTT (QoS 1) through a Molex 146153 antenna.
- Reference sensor set: SHT40 (temperature, humidity), LPS22HB (pressure), BH1750 (illuminance as a GHI
  proxy).
- Wind speed has no sensor on the reference node and is evaluated on the replayed data only.

**Embedded experiments.**
- The ESP32-S3 replays the SOLETE test split from flash and runs every experiment on the chip: 5 targets ×
  2 architectures × 3 ε × 2 DPS modes, plus 36 node scenarios. Each run is compared with the offline
  result: number of messages, number of inferences, and a CRC-32 over every int8 model output used.
- In deep-sleep cycles, the chip measures:
  - the wake-up time,
  - the awake time of a silent hour and of a re-plan hour,
  - the time to deliver one MQTT message from deep sleep (Wi-Fi association + DHCP + MQTT CONNECT +
    PUBLISH until PUBACK).
- Energy combines these measured times with datasheet currents. Current was not measured at the board
  (see Limitations).

## 2 Forecasting performance versus the strongest baseline

Test MAE over the 24 h horizon. Networks: mean ± std over 5 seeds. Δ: block-bootstrap 95 % CI with 168 h
blocks.

| Target | Persistence | Linear AR-X (strongest baseline) | MLP int8 | LSTM int8 | Best network − AR-X [95 % CI] |
|---|---|---|---|---|---|
| Temperature [°C] | 3.329 | **1.775** | 2.016 ± 0.067 | 1.982 ± 0.035 | LSTM +0.207 [+0.125, +0.364] |
| Humidity [–] | 0.144 | 0.074 | 0.074 ± 0.001 | **0.073 ± 0.001** | LSTM −0.001 [−0.004, +0.002] |
| Pressure [hPa] | 1.837 | **1.490** | 1.994 ± 0.023 | 1.705 ± 0.052 | LSTM +0.215 [+0.068, +0.375] |
| Wind speed [m/s] | 1.372 | 1.048 | 1.053 ± 0.027 | **1.046 ± 0.011** | LSTM −0.003 [−0.030, +0.028] |
| GHI [kW/m²] | 0.255 | 0.067 | **0.064 ± 0.000** | 0.065 ± 0.000 | MLP −0.003 [−0.006, −0.000] |

Findings:
- All learned models clearly beat the naive baselines over the 24 h horizon. Against persistence, the MAE
  is lower by 40 % for temperature, 49 % for humidity, 24 % for wind and 75 % for GHI.
- Against the strongest baseline (linear AR-X), the networks are:
  - significantly better only for GHI (MLP),
  - statistically equivalent for humidity and wind speed,
  - significantly worse for temperature and pressure.
- For pressure the LSTM is clearly better than the MLP: −0.29 hPa [−0.47, −0.17].

## 3 Transmitted-message reduction

**Single variable**, ESP32-S3 replay of the 1646 test hours with the deployed int8 models (identical on the
chip and offline). Values are messages in % of hours; the reduction versus periodic sending is 100 % minus
the value. Inferences per day are in parentheses.

| Target, ε = 10 % | Best baseline | MLP hourly | MLP anchored | LSTM hourly | LSTM anchored |
|---|---|---|---|---|---|
| Temperature | 7.2 (AR-X) | 9.7 (24/d) | 9.8 (2.8/d) | 8.3 (24/d) | 7.8 (2.2/d) |
| Humidity | 18.9 (AR-X) | 21.4 (24/d) | 20.8 (5.1/d) | 19.1 (24/d) | 18.7 (4.5/d) |
| Pressure | 1.2 (persistence) | 10.9 (24/d) | 1.9 (1.3/d) | 3.0 (24/d) | 1.2 (1.1/d) |
| Wind speed | 9.5 (AR-X) | 11.7 (24/d) | 10.6 (2.9/d) | 10.0 (24/d) | 9.5 (2.6/d) |
| GHI | 20.0 (AR-X) | 19.6 (24/d) | 18.2 (4.4/d) | 18.8 (24/d) | 18.2 (4.4/d) |

The single-variable DPS reduces transmitted messages by 79–99 % at ε = 10 %. Anchored DPS sends as many or
fewer messages than hourly DPS while running 4.7–18 times fewer inferences (ε = 10 %).
- The largest gain is pressure with the MLP, where messages drop from 10.9 % to 1.9 %. Here the recursive
  h = 1 use of a 24 h model is the weak point that anchoring removes.
- For pressure, the anchored LSTM (1.2 %) reaches persistence, the best baseline.
- Among the networks, the anchored LSTM sends the fewest messages for every target (tied with the MLP for
  GHI). Of all methods, only linear AR-X sends fewer, and only for temperature (7.2 % vs 7.8 %).

**Node with four sensors** (temperature, humidity, pressure, GHI; one MQTT message per hour; ε = 10 %).
Measured on the ESP32-S3: all 36 node scenarios reproduced exactly.

| Scheme | Messages % | Reduction vs periodic | Inferences / h |
|---|---|---|---|
| Periodic | 100.0 | – | 0 |
| Persistence DPS | 57.3 | 42.7 % | 0 |
| LSTM hourly DPS | 39.4 | 60.6 % | 4.00 |
| LSTM anchored, independent | 37.1 | 62.9 % | 0.51 |
| **LSTM anchored, piggyback** | **33.5** | **66.5 %** | 1.34 |
| MLP anchored, piggyback | 34.8 | 65.2 % | 1.39 |
| Linear AR-X anchored, piggyback (offline only) | 33.9 | 66.1 % | 1.36 |

At ε = 5 % the node reduction is 33.7 % (LSTM, piggyback). At ε = 2 %, at least one of the four variables
leaves the band in almost every hour, so the reduction drops to 5 %.

## 4 ESP32-S3 latency and memory

Measured on the chip at 240 MHz with ESP-NN. The latency figures are means over all invocations of all
benchmark runs.

| | LSTM int8 | MLP int8 |
|---|---|---|
| Inference latency mean (min–max) | 10.55 ms (10.38–11.25) | 0.79 ms (0.21–1.17)¹ |
| Interpreter init (AllocateTensors), needed after every deep-sleep wake | 1.64 ms | 1.38 ms |
| Model size (flash) | 11.1 kB | 20.0 kB |
| Tensor arena used (RAM) | 3.4 kB | 2.9 kB |
| Silent hour, anchored DPS, 4 variables (compare with plan) | 0.13 ms | 0.13 ms |
| Re-plan hour (init + 4 × 24 h inference) | 53.4 ms | – |

¹ The MLP weights are read from flash through the cache. The 0.21 ms minimum occurs when the MLP runs back
to back; the ~1.1 ms values occur when it is interleaved with other models. This explanation is likely but
not separately verified.

Firmware of the DPS node (ESP-IDF 6.0, Wi-Fi + MQTT + TFLite Micro + 5 LSTM models + replay data):
- image 1098 kB,
- static internal RAM 104 kB of 334 kB,
- TFLite Micro 57 kB of flash, ESP-NN 4 kB.

The AI part (TFLM + ESP-NN + model) needs about 72 kB of flash and under 4 kB of RAM per variable. The
network stack dominates the footprint.

Wake-up from deep sleep:
- 497.8 ms with the default ESP-IDF boot,
- 42.6 ms with `CONFIG_BOOTLOADER_SKIP_VALIDATE_IN_DEEP_SLEEP` and boot logs disabled.

One MQTT message from deep sleep took 1.79 s median (1.60–3.01 s, n = 5): IP after 1.16 s, then MQTT
CONNECT and PUBLISH with PUBACK, over a mobile hotspot to a public broker.

## 5 Energy savings

Reference node: ESP32-S3 + SHT40 + LPS22HB + BH1750, Wi-Fi + MQTT, waking every hour from deep sleep.
- Times are measured on the ESP32-S3 (wake-up, TFLM init, inference, Wi-Fi/MQTT message).
- Currents come from the datasheets: ESP32-S3 v2.2, SHT4x v7.3, LPS22HB Rev 4, BH1750FVI Rev.D.

Energy per event:

| Event | Energy |
|---|---|
| Deep-sleep floor (incl. sensor idle) | 96.1 mJ per hour |
| Wake-up | 7.7 mJ |
| Measurement of all sensors | 0.11 mJ |
| Inference event, LSTM (per variable) | 3.54 mJ |
| Inference event, MLP (per variable) | 0.63 mJ |
| One MQTT message | 594 mJ |

Node energy per hour on the 1646 h test replay:

| ε = 10 % | Energy [mJ/h] | Saving vs periodic | Saving vs persistence DPS |
|---|---|---|---|
| Periodic | 698.3 | – | – |
| Persistence DPS | 444.4 | 36.4 % | – |
| LSTM hourly DPS | 352.0 | 49.6 % | 20.8 % |
| LSTM anchored, independent | 326.0 | 53.3 % | 26.7 % |
| **LSTM anchored, piggyback** | **307.6** | **55.9 %** | **30.8 %** |
| MLP anchored, piggyback | 311.3 | 55.4 % | 29.9 % |

At ε = 5 %: 27.3 % saving vs periodic and 8.1 % vs persistence (LSTM, piggyback).

Messages dominate the energy budget: one MQTT message costs as much as about 170 LSTM inference events.
Anchoring cuts the inference energy from 14.1 to 4.7 mJ/h.

## 6 Best-performing architecture per target

Messages are in % of hours, ε = 10 %, test split. The first number is the deployed seed; the number in
brackets is the anchored-DPS mean over 5 seeds.

| Target | Most accurate 24 h forecaster | Fewest messages in anchored DPS | Best architecture |
|---|---|---|---|
| Temperature | Linear AR-X | AR-X 7.2; LSTM 7.8 [7.0]; MLP 9.8 [9.9] | LSTM (best network); AR-X equivalent |
| Humidity | LSTM ≈ AR-X ≈ MLP | LSTM 18.7 [24.3]; AR-X 18.9; MLP 20.8 [23.5] | LSTM ≈ MLP ≈ AR-X |
| Pressure | Linear AR-X; LSTM best network | LSTM 1.2 [1.0] = persistence 1.2; MLP 1.9 [1.9] | LSTM |
| Wind speed | LSTM ≈ AR-X ≈ MLP | LSTM 9.5 [10.3] = AR-X 9.5; MLP 10.6 [11.9] | LSTM |
| GHI | MLP (significant vs AR-X) | LSTM 18.2 [19.2] = MLP 18.2 [17.8] | MLP |
| **4-sensor node** | – | LSTM piggyback 33.5; AR-X 33.9; MLP 34.8 | LSTM: fewest messages; lowest energy among the networks (307.6 vs 311.3 mJ/h for MLP; AR-X 305.4 mJ/h with its inference cost neglected) |

Conclusion:
- The anchored LSTM is the best-performing network for temperature, pressure and wind speed, and for the
  4-sensor node as a whole.
- The MLP is best for GHI. It is also the cheapest network (0.8 ms vs 10.6 ms inference), at the cost of
  more messages for temperature and pressure.
- The margins are small. The node-level differences between LSTM, MLP and linear AR-X stay within
  1.3 percentage points of messages and 1.2 % of energy.
- Most of the gain comes from the anchored long-horizon protocol (4.7–18 × fewer inferences, same or fewer
  messages) and from piggybacking at node level (3.6–4.9 percentage points fewer messages for the networks at ε = 10 %),
  not from the choice of network.

## 7 Limitations

- **Energy is not measured as current at the board.** It combines times measured on the ESP32-S3 with
  datasheet currents for module-level hardware. On the ESP32-S3-DevKitC, the board LDO, USB-UART bridge and
  LED draw mA-level current in deep sleep, and this would dominate.
- **Replay, not field deployment.** Measurements are replayed from the SOLETE station (≈1650 test hours,
  summer 2019, one site). The reference sensors (SHT40, LPS22HB, BH1750) would need recalibration or
  fine-tuning. BH1750 measures illuminance, which is only a proxy for GHI.
- **Network conditions.** The Wi-Fi message time was measured over a mobile hotspot and a public broker. A
  LAN broker with a static IP and a stored channel would be faster.
- **Linear AR-X on the chip.** It was evaluated offline in float; its inference cost (2.9 k MAC) is
  neglected in the energy table.
- **Lost messages.** There is no resynchronisation after a lost message, only detection through the CRC of
  the shared buffer.
