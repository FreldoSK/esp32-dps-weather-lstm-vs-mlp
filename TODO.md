# TODO – DP: ESP32 DPS, LSTM vs MLP

Stav k 2026-11-26. Poradie podľa toho, koľko to pridá k hodnoteniu práce.

## Pokračovanie v práci (zapísané doma 2026-11-26)

Doma bežala nová verzia `long_horizon.py` (len persistence/SoD, uzly node3/node4w) pre SOLETE aj Jenu.
Výsledky sú v gite v `results/` (priečinok `out/` je ignorovaný, modely v gite nie sú):
- `results/solete_long_horizon.json` (domáce modely; tlak pretrénovaný),
- `results/chapter_tables.md` (výstup `make_tables.py`, **zatiaľ len SOLETE**).
- **Jena: nová verzia `long_horizon.py` doma nedobehla pred odchodom.** Ak ju session doma dokončí,
  pribudne `results/jena_long_horizon.json` (skontroluj `git pull`). Inak v práci Jenu prepočítať
  (najprv `compare_models.py` s `DPS_DATASET=jena`, ak tam nie sú Jena modely; potom `long_horizon.py`, ~35 min).

V práci:
1. `git switch chapter-results-jena; git pull`
2. Tabuľky z domácich výsledkov: skopírovať `results/solete_long_horizon.json` → `out/long_horizon.json`
   a `results/jena_long_horizon.json` → `out/jena/long_horizon.json`, potom `make_tables.py`
   (pracovné PC má aj `esp32_bench.json` a energiu → tabuľky E a F budú kompletné).
   Alternatíva s pracovnými modelmi SOLETE: `.venv\Scripts\python long_horizon.py` (~15 min, nová verzia kódu).
3. Energia s novými číslami uzla: `energy_model.py --reference-only`, potom znova `make_tables.py`.
4. Pokračovať bodmi kapitoly nižšie (prepis textu bez AR-X, Jena do kapitoly).
Ak treba Jena modely aj v práci: `$env:DPS_DATASET="jena"; compare_models.py --clock --seeds 0 1 2 3 4`
(~30 min s GPU; bez GPU dlhšie, `--jobs` paralelizuje TF časť).

## Kapitola do knihy „Advanced Computing Applications“: termín 15. 12. 2026 (stav 2026-11-26)

Návrh: `chapter/experimental_validation.md`, tabuľky: `make_tables.py` → `out/chapter_tables.md`.
Ukotvené DPS, benchmark na ESP32-S3 (96/96 bitovo zhodných), Wi-Fi + MQTT z deep sleep a energia
referenčného uzla sú hotové (pozri README, sekcia „Dlhý horizont“).

**Rozhodnutie 2026-11-26: porovnávame len s persistence a send-on-delta (SoD), nič viac.**
AR-X, sezónna persistence a klimatológia sú z `long_horizon.py` aj `make_tables.py` odstránené,
NLMS ani SoD s extrapoláciou sa nepridávajú.

Ďalej:
- [ ] **Prepísať text kapitoly bez AR-X** (sekcia baselines, tabuľky v texte, verdikt, sumárna tabuľka,
      „margins are small“, „AR-X on the chip“). Čísla brať z novo vygenerovaného `out/chapter_tables.md`.
- [ ] **Doplniť do kapitoly Jena Climate** ako overenie na druhom datasete (Tabuľka G: rovnaké hodinové
      veličiny T, RH, p, vietor; uzly node3 a node4w).
- [ ] Verdikt oproti SoD formulovať ako hranicu podľa ε (SOLETE: pri 10 % a 5 % vyhráva LSTM, pri 2 % SoD;
      Jena: siete vyhrávajú pri T a RH aj pri 2 %, vietor ≈ SoD, LSTM slabé pri tlaku pri 5/10 %).
      Čísla po prepočte skontrolovať (modely tlaku doma pretrénované, energia sa mení).
- [ ] Formulácia „out of scope“: meranie na doske v kapitole je, mimo rozsahu je iba terénne nasadenie
      s reálnymi senzormi a meraním prúdu (energia = časy namerané na čipe × prúdy z datasheetov).
- [ ] Benchmark ESP32 a energia (`out/esp32_bench.json`, `out/energy_reference.json`, `size.json`) sú len
      na pracovnom PC; po zmene `long_horizon.py` znova `energy_model.py --reference-only` a `make_tables.py`.
- [ ] Na pracovnom ESP32 je benchmark firmvér; živú ukážku vrátiš cez `cd firmware; idf.py -p COM36 flash`.

## Hotovo

- [x] Beh na ESP32-S3 overený end-to-end: 0 porušení ε, 345/345 CRC sync OK, tx zhodné s `sensor_sim.py --offline`
      (tabuľka v README, sekcia „Výsledok behu na ESP32-S3“).
- [x] Self-test na čipe prepočíta všetkých 1646 replay hodín (nielen 64 golden okien), všetko bitovo zhodné
      s `tflm_int8.py`, aj so zapnutým ESP-NN.
- [x] Rozhodnutie o prenose ide na senzore aj na serveri vo float64 cez rovnakú tabuľku `val[256]`
      (predtým `float` na ESP32 a float32 v Pythone kvôli NEP 50).

## Domáci PC (setup hotový 2026-11-25)

- [x] Mosquitto 2.1.4 (služba na Manual, firewall TCP 1883 len LocalSubnet), `paho-mqtt` v `.venv`.
- [x] ESP32-S3 na COM3, Wi-Fi + broker `mqtt://192.168.0.21:1883`, živý beh: 0 porušení ε, 69/69 CRC OK.
- [x] Modely tlaku (`out/clock`, `out/noclock`) boli zastarané (tréning pred opravou v2 tlaku, rozsah 3.38
      namiesto 64.55 mbar → 100 % tx). Pretrénované; ostatné veličiny a `clock_L48` overené.
- Pozn.: `out/` nie je v gite, modely sa medzi PC líšia (iné TF, iný tréning) → aj počty tx.
- Pozn.: ESP-IDF 6.1 cez EIM: po `Microsoft.v6.1.PowerShell_profile.ps1` treba znova nastaviť PATH
  (profil ho prepíše, chýba `cmake`). **Server spúšťať skôr ako ESP32.**

## Výskum (to, čo posunie prácu na A)

1. [ ] **Tréning konzistentný s DPS.** Model sa teraz učí 24h horizont, ale DPS používa len h = 1 a počas behu
       dostáva na vstup vlastné predikcie.
       - tréning na h = 1 (alebo vážená strata so silnou váhou na h = 1),
       - reziduálny výstup (predikcia zmeny oproti poslednej hodnote, persistence je potom „nulový model“),
       - scheduled sampling / tréning na trajektóriách DPS (vstupný buffer obsahuje predikcie podľa ε).
       Cieľ: poraziť persistence aj pri tlaku, vlhkosti a vetre.
2. [–] ~~Klasická DPS baseline NLMS / AR(p)~~ – zrušené rozhodnutím 2026-11-26 (len persistence + SoD).
3. [ ] **Štatistika.** `long_horizon.py` počíta block bootstrap sieť vs persistence a LSTM vs MLP;
       závery v texte formulovať podľa CI (n = 5 seedov → Wilcoxon min. p = 0.0625, prípadne ≥ 6 seedov).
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

## Druhý dataset: Jena Climate
- [x] Natrénované doma 2026-11-26 (5 seedov, MLP + LSTM, GPU, ~29 min s paralelným TF):
      ```
      $env:DPS_DATASET="jena"
      .venv\Scripts\python compare_models.py --clock --seeds 0 1 2 3 4   # stiahne dataset do data/
      .venv\Scripts\python long_horizon.py                               # -> out/jena/long_horizon.json
      ```
      Hodinové priemery 10 min dát (SOLETE 60 min sú tiež priemery), rovnaké veličiny T, RH, p, vietor
      (bez GHI), rovnaké jednotky. TEST 10 520 h (SOLETE 1646 h).
- [ ] Po dobehnutí `long_horizon.py` (SOLETE aj Jena, nová verzia bez AR-X) spustiť `make_tables.py`
      a skontrolovať Tabuľku G.
- Prvé čísla (ukotvené DPS, ε = 2 / 5 / 10 %, SoD vs LSTM): teplota 33.9 / 13.6 / 5.1 vs 20.8 / 7.4 / 1.9 %,
  vlhkosť 62.3 / 37.0 / 20.1 vs 53.2 / 25.1 / 11.6 %, tlak 16.9 / 6.4 / 2.6 vs 15.6 / 13.5 / 9.9 %,
  vietor 67.4 / 37.7 / 17.9 vs 69.2 / 38.7 / 16.4 %. Uzol T, RH, p, vietor pri 10 %: SoD 37.5 → LSTM 25.8 %.
