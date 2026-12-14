# TODO – DP: ESP32 DPS, LSTM vs MLP

Stav k 2026-11-26. Poradie podľa toho, koľko to pridá k hodnoteniu práce.

## Kapitola do knihy „Advanced Computing Applications“: termín 15. 12. 2026 (stav 2026-11-26)

Návrh: `chapter/experimental_validation.md`, tabuľky: `make_tables.py` → `out/chapter_tables.md`.
Editor chce: najlepšia predikcia vs. najsilnejší baseline, skutočná redukcia správ, skutočná úspora energie,
latencia a pamäť ESP32-S3, najlepšia architektúra pre každú veličinu. Body 1, 2, 4, 5, 6 sú v návrhu, bod 3 (energia)
je len čiastočne (časy z čipu × prúdy z datasheetov).

> **Zlúčené 2026-11-26 s vetvou z domáceho PC.** Rozhodnutie z rána 26. 11. (porovnávať len s persistence / SoD,
> AR-X vyhodiť) je **zrušené**: editor chce porovnanie s najsilnejším baseline, to je AR-X (sekcia 6.1, tabuľka H).
> Ponechané: AR-X, NLMS, SoD s extrapoláciou, rebase. Prevzaté z domáceho PC: paralelný TF export
> (`compare_models.py --jobs`), uzly node3 / node4w pre každý dataset, priečinok `results/` (domáce výsledky;
> SOLETE z domácich modelov s pretrénovaným tlakom, Jena v1). Modely tlaku na pracovnom PC sú správne (rozsah 64.55 mbar).

### 1. Prepočty (PC má 16 GB RAM: púšťať postupne, nie súbežne; 26. 11. ich Claude Code zastavil pre nedostatok pamäte)
- [ ] **Tréning NREL**: max 2–3 procesy naraz, popri tom nič iné (~1.5 h). Dáta sú už v `data/nrel_bms_hourly.csv`.
      ```
      $env:DPS_DATASET="nrel"; $env:OMP_NUM_THREADS="1"
      .venv\Scripts\python compare_models.py --clock --seeds 0 1 2 3 4 --targets "TEMPERATURE[degC]" > out_nrel_temp.log
      # ... rovnako HUMIDITY[%], Pressure[mbar], WIND_SPEED[m1s], GHI[kW1m2]
      ```
      `out_nrel_*.log` v koreni sú z prerušeného behu (iba seed 0), prepíšu sa.
- [ ] **`long_horizon.py` postupne: SOLETE → Jena → NREL** (každý ~75 min, 4 jadrá). Už obsahuje NLMS,
      send-on-delta s lineárnou extrapoláciou (linex) a rebase. `out/long_horizon.json` (SOLETE) je s rebase, ale bez
      NLMS/linex; `out/jena/long_horizon.json` je bez rebase aj bez nových baselines.
- [ ] `make_tables.py` → skontrolovať tabuľky C, G a H (H2 = s rebase). Tlak na Jene: overiť, či rebase opraví LSTM
      (anchored 9.7 % vs persistence 2.6 % pri ε = 10 %) a či „výhra“ MLP nad AR-X pri tlaku nezmizne (na SOLETE zmizla).

### 2. Energia (najslabší bod voči editorovi)
- [ ] **Zmerať prúd dosky** (PPK2 / INA219, ak je k dispozícii): deep sleep, prebudenie, inferencia, jedna MQTT správa.
      Nahradí prúdy z datasheetov → „actual energy savings“.
- [ ] **Citlivosť na cenu správy do tabuľky F a sekcií 4–5** (namerané 26. 11., `out/esp32_wifi_lan.json`, router + broker v LAN):
      správa z deep sleep 1147 ms s DHCP, **151 ms** so statickou IP + uloženým kanálom/BSSID (hotspot + verejný broker: 1790 ms).
      Energia správy 594 / 381 / 50 mJ → úspora uzla (LSTM piggyback, ε 10 %) vs periodické 55.9 / 51.3 / **18.6 %**,
      vs send-on-delta 27.9 / 24.0 / 4.3 %. Napísať poctivo: pri lacnej správe dominuje deep sleep a prínos DPS klesá.
      Treba rozšíriť `energy_model.py` / `make_tables.py` o druhý a tretí čas správy (pole `wifi_fast` v JSON).
- [ ] V texte: statická IP v praxi = rezervácia v routeri + fallback na plné skenovanie pri neúspechu.

### 3. Text kapitoly
- [ ] Doplniť NLMS a linex do sekcií 2, 3 a 6 (po prepočte).
- [ ] Sekcia 6.1 „When does a network pay off over AR-X?“ (hotová pre SOLETE + Jena, anchored) aktualizovať s rebase a NREL;
      odstrániť TODO poznámku v texte.
- [ ] Rebase opísať v metóde (prínos aj pre AR-X: tlak SOLETE 7.4 % → 0.8 % správ).
- [ ] Premenovať „Persistence DPS“ na send-on-delta v sekciách 3 a 5 (v tabuľkách už je).
- [ ] Generalizácia na 3 datasetoch (tabuľka G); uzly pomenovať podľa obsahu, nie „node5“ (v Jene má 4 veličiny).
- [ ] Limitations / Future work: hodinový krok (10-min dáta Jena/NREL sú k dispozícii), energia nie je meraná prúdom,
      Wi-Fi čas závisí od siete.
- [ ] ε je v % rozsahu (2/5/10 %), v tabuľkách je aj fyzikálna hodnota. V texte uviesť hodnoty v jednotkách
      (napr. 10 % = 3.8 °C pri teplote na SOLETE) a zdôvodniť voľbu.
- [ ] Chýba zvyšok kapitoly (úvod, súvisiaca práca, metóda, záver), ak sa nepíše inde.

### 4. Upratanie
- [ ] Na ESP32 je benchmark firmvér (`build_bench_lan`); živú ukážku vrátiš cez `cd firmware; idf.py -p COM36 flash`.
- [ ] Mosquitto: po meraní `Start-Service mosquitto` (služba počúva iba na localhost; pre ESP32 treba
      `mosquitto.exe -c mosquitto.conf -v` ako správca, firewall pravidlo „Mosquitto 1883“ je už vytvorené).

## Domáci PC (setup hotový 2026-11-25)

- [x] Mosquitto 2.1.4 (služba na Manual, firewall TCP 1883 len LocalSubnet), `paho-mqtt` v `.venv`.
- [x] ESP32-S3 na COM3, Wi-Fi + broker `mqtt://192.168.0.21:1883`, živý beh: 0 porušení ε, 69/69 CRC OK.
- [x] Modely tlaku (`out/clock`, `out/noclock`) boli zastarané (tréning pred opravou v2 tlaku, rozsah 3.38
      namiesto 64.55 mbar → 100 % tx). Pretrénované; ostatné veličiny a `clock_L48` overené.
- Pozn.: `out/` nie je v gite, modely sa medzi PC líšia (iné TF, iný tréning) → aj počty tx.
- Pozn.: ESP-IDF 6.1 cez EIM: po `Microsoft.v6.1.PowerShell_profile.ps1` treba znova nastaviť PATH
  (profil ho prepíše, chýba `cmake`). **Server spúšťať skôr ako ESP32.**

## Hotovo

- [x] Beh na ESP32-S3 overený end-to-end: 0 porušení ε, 345/345 CRC sync OK, tx zhodné s `sensor_sim.py --offline`
      (tabuľka v README, sekcia „Výsledok behu na ESP32-S3“).
- [x] Self-test na čipe prepočíta všetkých 1646 replay hodín (nielen 64 golden okien), všetko bitovo zhodné
      s `tflm_int8.py`, aj so zapnutým ESP-NN.
- [x] Rozhodnutie o prenose ide na senzore aj na serveri vo float64 cez rovnakú tabuľku `val[256]`
      (predtým `float` na ESP32 a float32 v Pythone kvôli NEP 50).
- [x] História 48 h, MLP vs LSTM vs CNN-LSTM, 5 seedov, GPU (`out_L48_clock.log`, README sekcia „48 h history“).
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
2. [ ] **Klasická DPS baseline: LMS / NLMS filter** (Santini & Römer, 2006) a AR(p). Oponent sa spýta,
       či sa neurónka oplatí proti filtru s pár parametrami. Pridať do `compare_models.py` vedľa persistence.
3. [x] **Štatistika.** Párový test cez seedy (Wilcoxon, prípadne bootstrap cez hodiny) pre LSTM vs persistence
       a LSTM vs MLP. Závery v texte formulovať podľa toho (dnes je rozdiel často v rámci rozptylu seedov).
       → Hotovo: Wilcoxon cez seedy + 24h block bootstrap cez hodiny (`stats()` v `compare_models.py`).
       Pozor: pri 5 seedoch je min. p Wilcoxona 0.0625. Na skutočný test cez seedy treba ≥ 6 seedov (ideálne 10).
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
- [x] `out_L48_clock.log` (história 48 h) je v README. Do textu ešte treba doplniť porovnanie 24 vs 48 h.

## Druhý dataset: Jena Climate (hotové 2026-11-26)
- [x] 5 seedov × 4 premenné + `long_horizon.py` (~1 h tréning + ~75 min long_horizon na 4 jadrách; test 10 520 h).
      Súhrny sú v gite: `out/jena/long_horizon.json`, `out/jena/long_horizon.log`, `out/jena/summary_5seeds.log`.
      ```
      $env:DPS_DATASET="jena"
      .venv\Scripts\python compare_models.py --clock --seeds 0 1 2 3 4   # stiahne dataset do data/
      .venv\Scripts\python long_horizon.py                               # -> out/jena/long_horizon.json
      .venv\Scripts\python make_tables.py                                # -> tabuľky A-J..D-J a G
      ```
- [x] Porovnanie so SOLETE: `out/chapter_tables.md`, Tabuľka G. Zistenia (TEST, anchored DPS, ε = 2 / 5 / 10 %):
  - Najlepší forecaster (VAL) sa zhoduje pri 3 zo 4 veličín: teplota LSTM, vietor LSTM, tlak AR-X na oboch;
    vlhkosť AR-X (SOLETE) vs. LSTM (Jena).
  - Anchored DPS opravuje hodinový DPS: teplota LSTM 26.9 / 11.6 / 5.9 % (hourly) -> 21.1 / 7.2 / 1.8 %,
    persistence 33.9 / 13.6 / 5.1 %. Inferencie 1–17 za deň namiesto 24.
  - AR-X je takmer rovnako dobrý ako LSTM v DPS (teplota 20.8 / 8.3 / 2.4, vlhkosť 53.4 / 26.0 / 12.5 vs. LSTM
    21.1 / 7.2 / 1.8 a 53.6 / 25.5 / 11.6). Rámcovať ako protokol, nie „sieť porazí baseline“.
  - Uzol node5 (T, RH, p, vietor) piggyback pri 10 %: AR-X 24.2, LSTM 24.8, MLP 24.3 vs. persistence 30.9 %
    paketov. Medzi modelmi je to remíza, zisk dáva protokol.
- [ ] Tlak na Jene, LSTM: anchored 16.6 / 12.8 / 9.7 % vs. persistence 16.9 / 6.4 / 2.6 % (MLP 17.2 / 5.5 / 2.2,
      SOLETE LSTM 15.5 / 3.8 / 1.0). S rastúcim ε skoro neklesá -> pravdepodobne bias/drift LSTM pri pomalom
      signáli. Preskúmať (bias plánu vs. horizont, rozptyl cez seedy 1.3–1.7) alebo v texte poctivo uviesť.
- [~] **Tretí dataset NREL SRRL BMS** (loader a dáta hotové 26. 11., tréning a long_horizon chýbajú) (Golden, CO, 1829 m, 2019–2022, 1 min -> hodinové priemery, rovnakých 5 veličín
      ako SOLETE vrátane GHI): `DPS_DATASET=nrel`, výstupy v `out/nrel/`, tabuľky A-N..D-N a G v `make_tables.py`.
      NREL je od 2025 „National Laboratory of the Rockies“: API je na `midcdmz.nlr.gov` (nrel.gov sa už neprekladá).
      Sťahovanie: 48 × ~64 MB, ~42 s/mesiac, cache po mesiacoch v `data/nrel_bms/`. Potom:
      `compare_models.py --clock --seeds 0 1 2 3 4` a `long_horizon.py` s `$env:DPS_DATASET="nrel"`.
- [ ] Názov uzla „node5“ znamená v SOLETE 5 premenných (s GHI), v Jene 4 (bez GHI). V texte ich pomenovať podľa
      obsahu, nie podľa čísla.
