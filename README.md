# ESP32 DPS: LSTM vs MLP pre predikciu environmentálnych veličín

Porovnanie malých neurónových sietí (MLP a LSTM, int8 TFLite pre ESP32) pre **Dual Prediction Scheme (DPS)**.
Senzor aj prijímač majú rovnaký model. Senzor pošle meranie len vtedy, keď sa predikcia líši od skutočnosti o viac ako ε.
Cieľ je čo najmenej prenosov pri zaručenej presnosti ±ε.

- **Dáta:** SOLETE (DTU Risø, [doi:10.11583/DTU.17040767](https://doi.org/10.11583/DTU.17040767)), hodinové,
  `SOLETE_Pombo_60min.h5`. Skript ho pri prvom spustení stiahne do `data/` (je v `.gitignore`, kontroluje sa md5).
  Tlak sa berie z verzie **v2**, ostatné veličiny z **v3**, pretože vo v3 je tlak takmer stále presne 1000 mbar.
  Split 70 / 15 / 15 % chronologicky.
  Výber modelu aj int8 kalibrácia idú len z train/val, test slúži iba na kontrolu.
- **Veličiny:** teplota, vlhkosť, tlak, rýchlosť vetra, GHI.
- **Čistenie tlaku (v2):** zástupné hodnoty 1000 / 2000 / 3000 mbar (výpadok, resp. výpadok s posunom +1000 o polnoci),
  susedné hodiny (hodinový priemer zmiešaný so zástupnou hodnotou) a 1h výkyvy > 3 mbar od kĺzavého 5h mediánu sa
  nahradia lineárnou interpoláciou. Takto sa doplní ~24 % hodín, hlavne v traine (aug 2018 – mar 2019 denne ~6–8 h).
- **Modely:** história 24 h → predikcia 24 h. MLP (7–13k param.) a LSTM (32 hid., 5–6k param.), torch → int8 TFLite.
- **Baseline:** persistence, sezónna persistence (24 h), klimatológia (len s časom).
- **ε:** 2 / 5 / 10 % rozsahu veličiny (0.1.–99.9. percentil trainu).

## Spustenie

```
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4           # bez času
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4 --clock   # s časom
```

- `--data <súbor>`: voliteľne lokálny súbor namiesto stiahnutia (použije sa pre všetky veličiny).
- `compare_models.py`: stiahnutie a príprava dát, tréning (torch, GPU ak je), export do ONNX, float vyhodnotenie, súhrn.
- `tf_convert.py`: beží ako samostatný proces. Robí TFLite f32/int8 (MLP cez onnx2tf, LSTM cez tf_keras, aby vznikol fused
  `UNIDIRECTIONAL_SEQUENCE_LSTM`) a ich vyhodnotenie.
- `--clock`: vstup obsahuje aj sin/cos hodiny a dňa v roku. Senzor musí poznať timestamp.
- Výstupy idú do `out/{clock,noclock}/<VELIČINA>/seedN/` a súhrn na koniec logu
  (`out_env_clock.log`, `out_env_noclock.log`).

Prostredie: Python 3.13, torch 2.15 (CPU stačí), `pip install "onnx2tf[tensorflow]==2.6.9" onnx_graphsurgeon pandas tables paho-mqtt`
(onnx2tf si sám pripne TF 2.21 + tf_keras, numpy 2.2.6, protobuf 7). Pôvodne Python 3.12, torch 2.15 (cu132), TF 2.19.1.

## Výsledky (s časom, int8, priemer 5 seedov, ε = 10 %)

tx % = podiel hodín, kedy senzor vysiela (menej je lepšie). Logy: `out_env4_clock.log`, `out_pressure_clock.log`
(Python 3.13, torch 2.15 CPU, TF 2.21, onnx2tf 2.6.9).

| veličina | najlepšia baseline | MLP | LSTM | | baseline TEST | MLP TEST | LSTM TEST |
|---|---|---|---|---|---|---|---|
| Teplota | persistence 10.1 | 10.5 | **6.6** | | 10.3 | 14.3 | **9.4** |
| Vlhkosť | persistence **27.0** | 35.3 | 30.4 | | 28.0 | 29.6 | **24.7** |
| Tlak | persistence **2.0** | 5.4 | 4.7 | | **1.2** | 8.3 | 4.8 |
| Vietor | persistence **13.3** | 18.1 | 15.6 | | 11.5 | 15.2 | **11.3** |
| GHI | sezónna 24 h 32.2 | **22.5** | 23.3 | | 29.8 | **18.7** | 19.6 |
| **priemer** | 16.9 | 18.4 | **16.1** | | 16.2 | 17.2 | **14.0** |

(prvé tri stĺpce VAL, podľa nich sa vyberá; TEST len na kontrolu)

**Záver:**
- LSTM s časom je celkovo najlepšie a pri každej veličine okrem GHI lepšie ako MLP. Má 10.9 kB (int8)
  a ~114k MAC na predikciu.
- Pri tlaku jednoznačne vyhráva persistence: tlak sa mení pomaly a model trénovaný na 24h horizont
  má pri h = 1 väčšiu chybu (MAE h=1: LSTM 0.57 mbar, persistence 0.30 mbar).
- Pri vlhkosti a vetre je persistence na VAL lepšia, na TEST LSTM. Rozdiel je v rámci rozptylu medzi seedmi.
- Oproti predošlému behu (GPU) sa čísla líšia o 0.4–3.4 b., čo je v rámci rozptylu medzi seedmi.

Ďalší krok: reziduálny výstup (predikcia zmeny oproti poslednej hodnote) + scheduled sampling (tréning konzistentný s DPS).

## Živá ukážka: ESP32-S3 → MQTT → server (prehrávanie SOLETE)

ESP32-S3 prehráva TEST časť SOLETE (24 h warm-up + 1646 h). Každú dátovú hodinu spustí int8 LSTM (s časom)
pre každú veličinu a pošle meranie cez MQTT iba vtedy, keď sa predikcia líši o viac ako ε. Server
(`dps_server.py`) spúšťa tie isté modely a dopĺňa chýbajúce hodiny predikciou.

- Zdieľaný buffer histórie je na oboch stranách v int8 doméne modelu. Všetky prevody float ↔ int8 idú cez
  tabuľky z `dps_live.py`, takže senzor a server sú bitovo zhodné. Kontroluje sa to cez CRC buffra
  (`sync` správa každých 24 h).
- Server nespúšťa model cez desktop TFLite, ale cez `tflm_int8.py`, čo je bitovo presný numpy prepis
  int8 kernelov TFLite Micro (LSTM 8x8→16, FC, STRIDED_SLICE). Desktop TFLite má iný integer LSTM kernel
  (iná sigmoid/tanh, iné preškálovanie, h sa resetuje na 0 namiesto zero-pointu) a pri h = 1 sa od ESP32 líši
  asi v 1/4 okien, čo by rozbilo synchronizáciu. `sensor_sim.py --backend tflite` ho ponecháva na porovnanie.
- Self-test: `export_firmware.py` pribalí ku každému modelu 64 golden okien (48 z replay + 16 náhodných) aj
  s očakávanými int8 výstupmi z `tflm_int8.py`. ESP32 ich po štarte prepočíta a výsledok (`<var>/selftest`)
  vypíše server. Navyše prepočíta **všetkých 1646 replay hodín** (h = 1) na trajektórii buffra Python senzora
  (`rp_buf`, `rp_qo`), takže zriedkavý rozdiel o 1 LSB sa medzi golden oknami neschová. Ak niečo nesedí,
  CRC chyby sa dajú čakať aj počas replay.
- Rozhodnutie o prenose ide na oboch stranách vo float64 cez tú istú tabuľku `val[256]` (int8 predikcia →
  hodnota). Pôvodne ESP32 počítal s `float` konštantami a Python vo float32 (NEP 50), čo sa mohlo rozísť
  pri hraničných hodinách.
- Server pozná aj skutočné hodnoty (je to replay), preto overuje, že chyba rekonštrukcie nikdy neprekročí ε.
- Model pre každú veličinu = seed s najnižším VAL int8 tx pri ε = 10 %.
- Server treba spustiť skôr ako ESP32: bez správy `start` ostatné správy ignoruje.

### Výsledok behu na ESP32-S3 (ε = 10 %, ESP-NN zapnuté, 240 MHz, broker test.mosquitto.org)

Self-test: 64 golden okien × 24 výstupov + 1646 replay hodín, všetko bitovo zhodné s `tflm_int8.py`
pri všetkých piatich modeloch. Počty prenosov sú presne rovnaké ako `sensor_sim.py --offline`.

| veličina | tx | tx % | MAE | max chyba | ε | porušenia | sync OK/zlé | inferencia priem. / max |
|---|---|---|---|---|---|---|---|---|
| teplota | 136 | 8.3 | 1.791 °C | 3.807 | 3.828 | 0 | 69/0 | 11.6 / 28.9 ms |
| vlhkosť | 315 | 19.1 | 0.025 | 0.070 | 0.070 | 0 | 69/0 | 11.2 / 28.9 ms |
| tlak | 49 | 3.0 | 3.268 mbar | 6.455 | 6.455 | 0 | 69/0 | 11.4 / 27.6 ms |
| vietor | 164 | 10.0 | 0.593 m/s | 1.493 | 1.497 | 0 | 69/0 | 11.0 / 26.2 ms |
| GHI | 309 | 18.8 | 0.019 kW/m² | 0.077 | 0.078 | 0 | 69/0 | 11.1 / 23.9 ms |

Arena 3448 B na model, model 11.1 kB. Výstup: `out/live.sqlite`.

| súbor | čo robí |
|---|---|
| `dps_live.py` | spoločné jadro: načítanie int8 modelu, kvantizačné tabuľky, replay dáta, logika senzora |
| `tflm_int8.py` | numpy prepis int8 kernelov TFLite Micro (bitovo zhodný s ESP32), bez závislosti na TF |
| `sensor_sim.py` | Python náhrada ESP32 (`--offline` = len spočíta prenosy) |
| `dps_server.py` | MQTT prijímač, rekonštrukcia, kontrola ε a CRC, výstup do `out/live.sqlite` |
| `export_firmware.py` | vygeneruje `firmware/main/dps_data.{h,cc}` (modely, tabuľky, replay dáta, self-test vektory) |
| `firmware/` | ESP-IDF 6 projekt (TFLite Micro, WiFi, MQTT) |
| `mosquitto.conf` | broker počúvajúci na sieti (pre ESP32) |
| `energy_model.py` | energetický model DPS (datasheet ESP32-S3 / SX1262): Wi-Fi, BLE, LoRa → `out/energy.json` |

Postup:

```
# 1. modely (s časom) a dáta pre firmvér
.venv\Scripts\python compare_models.py --seeds 0 1 2 3 4 --clock
.venv\Scripts\python export_firmware.py

# 2. broker (služba Mosquitto počúva len na localhoste -> zastaviť ju a spustiť s konfigom pre sieť,
#    vo Windows firewalle povoliť TCP 1883)
"C:\Program Files\mosquitto\mosquitto.exe" -c mosquitto.conf -v

# 3. server
.venv\Scripts\python dps_server.py

# 4a. bez hardvéru: emulátor senzora
.venv\Scripts\python sensor_sim.py --hour-ms 50

# 4b. ESP32-S3 (ESP-IDF 6.0 PowerShell): WiFi, IP brokera a ε v menuconfig -> "DPS sensor"
cd firmware
idf.py set-target esp32s3
idf.py menuconfig
idf.py -p COM36 flash monitor
```

## Energetický model: oplatí sa inferencia na senzore?

`energy_model.py` → `out/energy.json`, `out/energy_model.log`. Prúdy sú **z datasheetov**, nie sú namerané:
ESP32-S3 Datasheet v2.2, sekcia 5.6, tabuľky 5-7 až 5-10 (3.3 V, 25 °C), a SX1261/2 Data Sheet Rev. 1.2,
tabuľky 3-5 a 3-6, Time-on-Air podľa sekcie 6.1.4. Namerané je len trvanie inferencie int8 LSTM na ESP32-S3
(11.0 ms pri 240 MHz s ESP-NN).

Senzor sa v každej schéme raz za hodinu zobudí z deep sleep a zmeria hodnotu. Táto časť je všade rovnaká,
preto ju model vynecháva. Líši sa len toto:

- bez DPS (periodicky): `E = E_tx`
- DPS s modelom: `E = E_inf + p · E_tx`, kde `p` je podiel hodín, v ktorých sa prenáša
- DPS s persistence: `E = p_pers · E_tx` (bez inferencie)

LSTM sa teda oplatí oproti persistence len vtedy, keď ušetrí aspoň `E_inf / E_tx` prenosov.

| udalosť | predpoklad | energia |
|---|---|---|
| inferencia LSTM | 11.0 ms × 87.9 mA (240 MHz, 1 jadro, 128-bit, Typ2) | 3.19 mJ |
| inferencia MLP | 1.28 ms (**odhad** podľa MAC, MLP nie je vo firmvéri) | 0.37 mJ |
| Wi-Fi správa | pripojenie z deep sleep 1.5 s (0.5–3 s): 95 % RX 88 mA, 5 % TX 340 mA | 498 mJ (166–996) |
| BLE správa | štart stacku 0.1 s (0.03–0.3) pri 54.6 mA + 3× advertising na 3 kanáloch, TX 0 dBm 176 mA | 19.7 mJ (7.1–55.8) |
| LoRaWAN SF7 | 17 B, ToA 51.5 ms × 45 mA (+14 dBm), okná RX1/RX2, ESP32 v light sleep | 12.3 mJ |
| LoRaWAN SF12 | 17 B, ToA 1319 ms × 45 mA, okná RX1/RX2 | 204 mJ |

Časy pripojenia Wi-Fi a štartu BLE stacku v datasheete nie sú, ide o predpoklady s rozsahom. Pre Wi-Fi
je opora v logu z ESP32-S3: od autentifikácie po pridelenie IP (WPA2, DHCP) to trvalo 1.16 s.

**Minimálny pokles prenosov, pri ktorom sa LSTM oplatí oproti persistence:** Wi-Fi 0.64 p. b. (0.32–1.92),
LoRa SF12 1.6 p. b., BLE 16 p. b. (5.7–45), LoRa SF7 26 p. b. Pri drahom rádiu je inferencia zanedbateľná.
Pri lacnom rádiu stojí jedna inferencia toľko ako štvrtina až šestina prenosu.

**Po veličinách** (TEST, int8, priemer 5 seedov, kde „+“ znamená, že LSTM spotrebuje menej energie ako
persistence; poradie ε = 2 / 5 / 10 %):

| veličina | Wi-Fi | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---|---|---|
| teplota | − − + | − − − | − − − | − − − |
| vlhkosť | − − + | − − − | − − − | − − + |
| tlak | − − − | − − − | − − − | − − − |
| vietor | − − − | − − − | − − − | − − − |
| GHI | − + + | − − + | − − − | − + + |

**Uzol s 5 veličinami** (jeden paket za hodinu s hodnotami, ktoré treba poslať; replay TEST 1646 h,
nasadené int8 LSTM bitovo zhodné s ESP32, 5 inferencií za hodinu). Hodnoty sú v mJ za hodinu:

| ε | schéma | hodiny s paketom | Wi-Fi | BLE | LoRa SF7 | LoRa SF12 |
|---|---|---|---|---|---|---|
| 10 % | periodicky | 100 % | 498.0 | 19.9 | 13.1 | 204.5 |
| 10 % | persistence | 61.1 % | 304.1 | 12.1 | 7.5 | 124.8 |
| 10 % | LSTM | 44.5 % | **237.7** | 24.7 | 21.5 | **107.0** |
| 5 % | persistence | 79.8 % | 397.5 | 15.8 | 9.9 | 163.2 |
| 5 % | LSTM | 79.8 % | 413.2 | 31.7 | 25.8 | 179.1 |
| 2 % | persistence | 93.9 % | 467.7 | 18.6 | 11.6 | 192.0 |
| 2 % | LSTM | 98.1 % | 504.6 | 35.4 | 28.1 | 216.6 |

Pre porovnanie: samotný deep sleep ESP32-S3 (7 µA) stojí 83.2 mJ/h. Tento základ v tabuľke nie je
a pri reálnej doske (regulátor, senzor) je vyšší.

Závery:

- DPS s LSTM sa energeticky oplatí len pri drahom prenose (Wi-Fi s pripájaním z deep sleep, LoRa SF12) a pri
  ε = 10 %. Uzol vtedy spotrebuje o 52 % menej ako pri periodickom posielaní cez Wi-Fi a o 22 % menej ako
  DPS s persistence (pri LoRa SF12 o 48 % a 14 %).
- Pri BLE a LoRa SF7 stojí 5 inferencií za hodinu (16 mJ) viac, ako DPS ušetrí. LSTM je tam horšie aj
  ako periodické posielanie a lepšia je persistence bez modelu.
- Pri ε = 2 % a 5 % je v uzle aspoň jedna z piatich veličín skoro každú hodinu mimo tolerancie. Počet
  paketov tak klesá málo a DPS takmer nič nešetrí.
- Pri trvalom pripojení k Wi-Fi (modem sleep, ako vo firmvéri teraz) je jeden paket lacný a spotrebu
  určuje udržiavanie spojenia. DPS má zmysel len s rádiom, ktoré sa medzi prenosmi vypína.
- Lacnejší model (MLP, odhadom 0.37 mJ) posúva hranicu výrazne nadol. Pri lacných rádiách preto viac
  záleží na cene inferencie ako na tom, o koľko percent menej sa prenáša.

Obmedzenia: prúdy sú typické hodnoty z datasheetov, nie merania dosky. Neuvažuje sa reinicializácia
TFLM po prebudení (`AllocateTensors`), meranie senzora, straty v regulátore ani opakované prenosy
pri strate paketu.

## Dlhý horizont: ukotvené DPS a benchmark na ESP32-S3

**Ukotvené (plan-based) DPS:** po každom prenose obe strany raz spočítajú celý 24h plán. V ďalších hodinách
senzor iba porovnáva meranie s `plan[k]`, čo je priama predikcia na k+1 hodín, presne ako bol model
natrénovaný. Pri prekročení ε prenesie meranie a obe strany spočítajú nový plán. Po 24 tichých hodinách sa
plán prepočíta bez prenosu. Inferencia teda beží iba pri udalostiach.

Na úrovni uzla (jedna MQTT správa za hodinu) sú dva režimy:
- **independent:** správa nesie iba veličiny mimo ε,
- **piggyback:** správa nesie všetky veličiny a všetky sa ukotvia na skutočných hodnotách.

Ďalšia baseline je **lineárny AR-X** (ridge, priamy 24h výstup, rovnaké vstupy ako siete).

| skript | čo robí |
|---|---|
| `long_horizon.py` | predikcia (MAE podľa h, block bootstrap), DPS hodinové vs ukotvené, uzly so 4 / 5 veličinami → `out/long_horizon.json` |
| `export_bench.py` | int8 LSTM + MLP a očakávané výsledky (počty, CRC všetkých výstupov) → `firmware/main/dps_bench.{h,cc}` |
| `firmware/main/bench.cc` | benchmark na čipe (`CONFIG_DPS_BENCH`): replay všetkých experimentov, latencia, init, pamäť, cykly deep sleep, Wi-Fi + MQTT správa |
| `bench_capture.py` | zachytí výstup benchmarku → `out/esp32_bench.json` |
| `energy_model.py --reference-only` | energia referenčného uzla (SHT40, LPS22HB, BH1750, Wi-Fi + MQTT) z nameraných časov → `out/energy_reference.json` |
| `make_tables.py` | všetky tabuľky kapitoly → `out/chapter_tables.md` |
| `chapter/experimental_validation.md` | návrh kapitoly (EN) |

```
.venv\Scripts\python long_horizon.py
.venv\Scripts\python export_bench.py
cd firmware
# sdkconfig.bench = sdkconfig + CONFIG_DPS_BENCH=y (watchdog úloh vypnutý);
# sdkconfig.bench2 = rýchly boot (SKIP_VALIDATE_IN_DEEP_SLEEP, bez logov) + CONFIG_DPS_BENCH_SKIP_REPLAY=y
idf.py -B build_bench -D SDKCONFIG=sdkconfig.bench -p COM36 build flash
C:\Espressif\tools\python\v6.0.2\venv\Scripts\python.exe ..\bench_capture.py --port COM36
cd ..
.venv\Scripts\python energy_model.py --reference-only
.venv\Scripts\python make_tables.py
```

Výsledok na ESP32-S3:
- **Bitová zhoda:** 96 / 96 behov (5 veličín × LSTM/MLP × 3 ε × 2 režimy + 36 scenárov uzla) je bitovo
  zhodných s `long_horizon.py`.
- **Latencia a inicializácia:** LSTM 10.55 ms, MLP 0.79 ms; init (AllocateTensors) 1.6 / 1.4 ms.
- **Prebudenie z deep sleep:** 498 ms (predvolený boot), 42.6 ms (rýchly boot).
- **MQTT správa z deep sleep:** 1.79 s (medián cez hotspot).
- **Uzol so 4 veličinami, ε = 10 %, LSTM ukotvené + piggyback:**
  - 33.5 % hodín so správou (−66.5 % oproti periodickému posielaniu),
  - energia −55.9 % oproti periodickému posielaniu a −30.8 % oproti DPS s persistence.
- **Lineárny AR-X** je pri predikcii teploty a tlaku presnejší ako siete. Na úrovni uzla je rozdiel medzi
  LSTM, MLP a AR-X ≤ 1.3 p. b.
