# TODO – DP: ESP32 DPS, LSTM vs MLP

Stav k 2026-11-24. Poradie podľa toho, koľko to pridá k hodnoteniu práce.

## Kapitola do knihy „Advanced Computing Applications“: termín 15. 12. 2026 (stav 2026-11-25)

Návrh: `chapter/experimental_validation.md`, tabuľky: `make_tables.py` → `out/chapter_tables.md`.
Ukotvené DPS, benchmark na ESP32-S3 (96/96 bitovo zhodných), Wi-Fi + MQTT z deep sleep a energia
referenčného uzla sú hotové (pozri README, sekcia „Dlhý horizont“).

Ďalej (rozhodnuté, ešte neurobené):
- [ ] V kapitole aj v tabuľkách premenovať „persistence“ na **send-on-delta (persistence DPS)**, sú identické.
      Verdikt oproti send-on-delta formulovať ako hranicu: pri ε = 10 % LSTM vyhráva (uzol −42 % správ,
      −30.8 % energie), pri ε = 5 % ešte vyhráva (−8.1 % energie), pri ε = 2 % je lepší send-on-delta (+9.6 %).
- [ ] Pridať baseline **NLMS adaptívny filter** (Santini & Römer 2006) a **send-on-delta s lineárnou
      extrapoláciou** do `long_horizon.py` (single var + uzol) a do `make_tables.py`.
- [ ] Vo verdikte oproti lineárnemu AR-X uviesť poctivo: v predikcii nie je sieť jednoznačne lepšia
      (AR-X lepší pri teplote a tlaku, MLP pri GHI, inak remíza); hlavný prínos je protokol (ukotvené DPS + piggyback).
- [ ] Formulácia „out of scope“: meranie na doske v kapitole je, mimo rozsahu je iba terénne nasadenie
      s reálnymi senzormi a meraním prúdu (energia = časy namerané na čipe × prúdy z datasheetov).
- [ ] Na ESP32 je teraz benchmark firmvér; živú ukážku vrátiš cez `cd firmware; idf.py -p COM36 flash`.
- [ ] Commitnúť nové skripty (`long_horizon.py`, `export_bench.py`, `bench_capture.py`, `make_tables.py`,
      `energy_model.py`, `firmware/main/bench.cc`, `chapter/`); `sdkconfig.bench*` obsahujú heslo k Wi-Fi a sú v .gitignore.

## Hotovo

- [x] Beh na ESP32-S3 overený end-to-end: 0 porušení ε, 345/345 CRC sync OK, tx zhodné s `sensor_sim.py --offline`
      (tabuľka v README, sekcia „Výsledok behu na ESP32-S3“).
- [x] Self-test na čipe prepočíta všetkých 1646 replay hodín (nielen 64 golden okien), všetko bitovo zhodné
      s `tflm_int8.py`, aj so zapnutým ESP-NN.
- [x] Rozhodnutie o prenose ide na senzore aj na serveri vo float64 cez rovnakú tabuľku `val[256]`
      (predtým `float` na ESP32 a float32 v Pythone kvôli NEP 50).

## Pred pokračovaním doma (setup)

- [ ] `out/` nie je v gite (modely, výsledky seedov, `live.sqlite`). Buď skopírovať `out/clock/` z tohto PC,
      alebo pretrénovať: `compare_models.py --seeds 0 1 2 3 4 --clock` (výsledky sa môžu mierne líšiť,
      potom znova `export_firmware.py` a flash).
- [ ] `firmware/sdkconfig` nie je v gite (je v ňom heslo k WiFi). Doma: `idf.py set-target esp32s3`,
      `idf.py menuconfig` → „DPS sensor“: SSID, heslo, broker, ε = 10, rýchlosť 1000 ms/h (alebo 200 na test).
- [ ] Broker: radšej lokálny Mosquitto (`mosquitto.conf`, firewall TCP 1883) ako `test.mosquitto.org`.
- [ ] **Server spúšťať skôr ako ESP32**, inak zmešká správu `start` (import torch trvá pár sekúnd).
- [ ] COM port bude doma iný (`idf.py -p COMx flash monitor`).

## Výskum (to, čo posunie prácu na A)

1. [ ] **Tréning konzistentný s DPS.** Model sa teraz učí 24h horizont, ale DPS používa len h = 1 a počas behu
       dostáva na vstup vlastné predikcie.
       - tréning na h = 1 (alebo vážená strata so silnou váhou na h = 1),
       - reziduálny výstup (predikcia zmeny oproti poslednej hodnote, persistence je potom „nulový model“),
       - scheduled sampling / tréning na trajektóriách DPS (vstupný buffer obsahuje predikcie podľa ε).
       Cieľ: poraziť persistence aj pri tlaku, vlhkosti a vetre.
2. [ ] **Klasická DPS baseline: LMS / NLMS filter** (Santini & Römer, 2006) a AR(p). Oponent sa spýta,
       či sa neurónka oplatí proti filtru s pár parametrami. Pridať do `compare_models.py` vedľa persistence.
3. [ ] **Štatistika.** Párový test cez seedy (Wilcoxon, prípadne bootstrap cez hodiny) pre LSTM vs persistence
       a LSTM vs MLP. Závery v texte formulovať podľa toho (dnes je rozdiel často v rámci rozptylu seedov).
4. [x] **Energetický model.** (hotovo z datasheetov: `energy_model.py`, sekcia v README; meranie prúdu INA219/PPK2 zostáva voliteľné) Menej prenosov ešte neznamená menšiu spotrebu. Energia inferencie
       (~11 ms × 5 modelov pri 240 MHz, namerané) proti energii jedného prenosu pri WiFi (vrátane
       pripojenia / modem sleep), BLE a LoRa. Ukázať, od akého tx % sa DPS oplatí. Ideálne zmerať prúd
       (INA219 / PPK2), inak z datasheetu.
5. [ ] Vyhodnotiť aj ε = 2 % a 5 % na ESP32 (stačí zmeniť ε v menuconfig, `export_firmware.py --replay-eps`).

## Text práce

- [ ] Samostatná kapitola o bitovej zhode senzora a servera: prečo desktop TFLite nestačí (iný integer LSTM
      kernel), numpy prepis TFLM, int8 buffer, tabuľky, golden + replay self-test, CRC sync, float64 rozhodnutie.
- [ ] Obmedzenia: test len ~1650 h (jún – august 2019), jedno miesto, hodinový krok, replay namiesto reálneho
      senzora, žiadny mechanizmus na resynchronizáciu po strate správy (len detekcia cez CRC).
- [ ] Budúca práca: resync protokol (server si pri CRC chybe vyžiada buffer), reálny senzor (BME280),
      viac staníc / sezón.
- [ ] `out_L48_clock.log` (história 48 h) zatiaľ nie je spomenutý v README ani v texte. Doplniť alebo vyhodiť.

## Druhý dataset: Jena Climate (rozpracované 2026-11-25)
- [ ] Výsledky nie sú v gite (`out/` je ignorované). Doma treba spustiť znova (~1–2 h na 4 jadrách, bez GPU):
      ```
      $env:DPS_DATASET="jena"
      .venv\Scripts\python compare_models.py --clock --seeds 0 1 2 3 4   # stiahne dataset do data/
      .venv\Scripts\python long_horizon.py                               # -> out/jena/long_horizon.json
      ```
- [ ] Porovnať LSTM / MLP / SoD (persistence) / AR-X so SOLETE. Uzly: node5 = T, RH, p, vietor; node3 = T, RH, p.
- Prvé čísla (teplota, seed 0, hourly DPS, test): LSTM int8 24.8 / 10.4 / 5.3 % správ pri ε = 2 / 5 / 10 %,
  SoD 33.9 / 13.6 / 5.1 %. Na rozdiel od SOLETE tu LSTM vyhráva aj pri ε = 2 %, pri 10 % je to remíza.
