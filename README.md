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

## História 48 h: MLP vs LSTM vs CNN-LSTM (s časom, int8, 5 seedov, ε = 10 %)

`compare_models.py --seeds 0 1 2 3 4 --clock --hist 48` → `out_L48_clock.log`, výstupy v `out/clock_L48/`
(GPU RTX 3060, cca 30 min). CNN-LSTM = Conv1d (16 kanálov, k = 3, stride 2 → 24 krokov) + ReLU pred LSTM(32).
Nové baseline: **AR(6)** (najmenšie štvorce na train, h = 1) a **NLMS** (rád 6, μ = 0.03 vybrané na VAL,
štartuje ako persistence, adaptuje sa online na zdieľanom buffri, takže senzor a server zostanú synchrónne).

| veličina | najlepšia baseline (VAL) | base | MLP | LSTM | CNN-LSTM | | base TEST | MLP TEST | LSTM TEST | CNN-LSTM TEST |
|---|---|---|---|---|---|---|---|---|---|---|
| Teplota | persistence | 10.1 | 9.8 | **7.0** | 8.3 | | **10.3** | 13.9 | 13.3 | 11.8 |
| Vlhkosť | AR(6) | **21.6** | 35.1 | 29.5 | 30.4 | | **21.2** | 29.1 | 25.2 | 26.0 |
| Tlak | persistence | **2.0** | 8.0 | 5.9 | 8.0 | | **1.2** | 11.6 | 2.7 | 6.8 |
| Vietor | persistence | **13.3** | 21.2 | 15.8 | 17.0 | | **11.5** | 15.7 | 12.3 | 13.1 |
| GHI | sezónna 24 h | 32.2 | 22.7 | 23.2 | **22.3** | | 29.8 | 19.3 | 19.1 | **18.6** |
| **priemer** | | **15.8** | 19.4 | 16.3 | 17.2 | | 14.8 | 17.9 | **14.5** | 15.3 |

| model (L = 48) | parametre | MAC / predikcia | int8 |
|---|---|---|---|
| MLP | 21 144 | 21 k | 27.0 kB |
| LSTM | 5 784 | 228 k | 10.9 kB |
| CNN-LSTM | 7 448 | 154 k | 14.4 kB |

**Štatistika** (log, sekcie „paired tests“): Wilcoxon cez seedy (pri n = 5 je najmenšie možné p = 0.0625, takže
sám nikdy nevyjde významný) a 24h moving-block bootstrap cez hodiny priemerného tx indikátora (zachytáva len
variabilitu hodín, nie seedov). Pri ε = 10 %:
- **LSTM < MLP** pri teplote, vlhkosti, tlaku a vetre na VAL aj TEST (vo väčšine 5/5 alebo 4/5 seedov, bootstrap
  p < 0.001, okrem teploty na TEST). Pri GHI sú všetky tri modely rovnaké.
- **CNN-LSTM vs LSTM:** na VAL je CNN-LSTM horší pri teplote, tlaku a vetre (+0.8 až +4 b.), na TEST pri tlaku
  a vetre horší, pri teplote lepší (−1.5 b.). Pri GHI a vlhkosti nie je rozdiel významný. Má o 1/3 menej MAC
  ako LSTM, ale o 1/3 väčší model.
- **Neurónka vs baseline:** jasne vyhráva len pri GHI (−9 až −11 b. proti sezónnej persistence, 5/5 seedov).
  Pri teplote je LSTM lepšie na VAL (−3.1 b., 5/5 seedov), ale na TEST je horšie (+3.0 b.). Pri tlaku, vlhkosti
  a vetre sú baseline lepšie.

**48 h vs 24 h:** dlhšia história nepomohla. LSTM má v priemere 16.3 / 14.5 % (VAL / TEST) proti 16.1 / 14.0 %
pri 24 h, MLP sa zhoršilo (18.4 → 19.4 % VAL), pretože má 2× viac parametrov. Výpočet LSTM sa zdvojnásobí
(114k → 228k MAC).

**AR(6) a DPS spätná väzba:** AR(6) má pri tlaku najlepšiu MAE na h = 1 (0.17 mbar vs 0.30 pri persistence),
ale v DPS je najhoršia (38 % tx pri ε = 10 %). Keď sa buffer naplní vlastnými predikciami, rekurzia sa sťahuje
k dlhodobému priemeru. Presnosť na jeden krok teda nepredpovedá počet prenosov v DPS, čo je argument pre
tréning konzistentný s DPS (TODO bod 1).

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
