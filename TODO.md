# TODO – DP: ESP32 DPS, LSTM vs MLP

Stav k 2026-11-24. Poradie podľa toho, koľko to pridá k hodnoteniu práce.

## Hotovo

- [x] Beh na ESP32-S3 overený end-to-end: 0 porušení ε, 345/345 CRC sync OK, tx zhodné s `sensor_sim.py --offline`
      (tabuľka v README, sekcia „Výsledok behu na ESP32-S3“).
- [x] Self-test na čipe prepočíta všetkých 1646 replay hodín (nielen 64 golden okien), všetko bitovo zhodné
      s `tflm_int8.py`, aj so zapnutým ESP-NN.
- [x] Rozhodnutie o prenose ide na senzore aj na serveri vo float64 cez rovnakú tabuľku `val[256]`
      (predtým `float` na ESP32 a float32 v Pythone kvôli NEP 50).
- [x] História 48 h, MLP vs LSTM vs CNN-LSTM, 5 seedov, GPU (`out_L48_clock.log`, README sekcia „História 48 h“).
      48 h nepomohla, LSTM je stále najlepšia sieť, CNN-LSTM je zväčša medzi LSTM a MLP.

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
2. [x] **Klasická DPS baseline: LMS / NLMS filter** (Santini & Römer, 2006) a AR(p). Oponent sa spýta,
       či sa neurónka oplatí proti filtru s pár parametrami. Pridať do `compare_models.py` vedľa persistence.
       → Hotovo: `ar` (AR(6)) a `nlms` (μ = 0.03). AR vyhráva pri vlhkosti (21.6 % tx), pri tlaku je v DPS
       najhoršia napriek najlepšej MAE h = 1. Zatiaľ len pri L = 48, pre L = 24 treba pretrénovať.
3. [x] **Štatistika.** Párový test cez seedy (Wilcoxon, prípadne bootstrap cez hodiny) pre LSTM vs persistence
       a LSTM vs MLP. Závery v texte formulovať podľa toho (dnes je rozdiel často v rámci rozptylu seedov).
       → Hotovo: Wilcoxon cez seedy + 24h block bootstrap cez hodiny (`stats()` v `compare_models.py`).
       Pozor: pri 5 seedoch je min. p Wilcoxona 0.0625. Na skutočný test cez seedy treba ≥ 6 seedov (ideálne 10).
4. [ ] **Energetický model.** Menej prenosov ešte neznamená menšiu spotrebu. Energia inferencie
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
- [x] `out_L48_clock.log` (história 48 h) je v README. Do textu ešte treba doplniť porovnanie 24 vs 48 h.
