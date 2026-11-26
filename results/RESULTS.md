# Aktuálne výsledky (domáci PC, 2026-11-26)

Ukotvené DPS, TEST replay, int8 modely (nasadený seed), % odoslaných správ (menej = lepšie).
Porovnanie len so **SoD** (send-on-delta = persistence DPS). Najlepšia hodnota **tučne**.

- SOLETE: `solete_long_horizon.json` (nová verzia `long_horizon.py`, TEST 1646 h; modely tlaku doma pretrénované).
- Jena Climate: `jena_long_horizon_v1.json` (prvý beh, ešte so starou verziou `long_horizon.py` s AR-X;
  čísla SoD / MLP / LSTM sú platné, chýba uzol node4w; TEST 10 520 h). **Treba prepočítať novou verziou v práci.**
- Obe sady hodinové (priemery), rovnaké veličiny T, RH, p, vietor (Jena nemá GHI), rovnaké jednotky.

## Jedna veličina: SoD / MLP / LSTM

| Veličina | ε | SOLETE SoD | SOLETE MLP | SOLETE LSTM | Jena SoD | Jena MLP | Jena LSTM |
|---|---|---|---|---|---|---|---|
| Teplota | 2 % | **47.0** | 58.1 | 52.7 | 33.9 | 22.8 | **20.8** |
| | 5 % | 22.2 | 24.7 | **19.6** | 13.6 | **6.4** | 7.4 |
| | 10 % | 10.3 | 8.3 | **6.3** | 5.1 | **1.6** | 1.9 |
| Vlhkosť | 2 % | **59.2** | 78.0 | 73.1 | 62.3 | 58.8 | **53.2** |
| | 5 % | 44.3 | 49.0 | **40.5** | 37.0 | 29.2 | **25.1** |
| | 10 % | 28.0 | 22.1 | **17.0** | 20.1 | 12.3 | **11.6** |
| Tlak | 2 % | **9.6** | 22.2 | 11.3 | 16.9 | 15.8 | **15.6** |
| | 5 % | **3.2** | 6.0 | 3.3 | 6.4 | **5.5** | 13.5 |
| | 10 % | **1.2** | 1.3 | 1.4 | 2.6 | **2.2** | 9.9 |
| Vietor | 2 % | **54.9** | 73.8 | 60.8 | **67.4** | 71.4 | 69.2 |
| | 5 % | **26.2** | 38.5 | 28.4 | **37.7** | 39.8 | 38.7 |
| | 10 % | 11.5 | 11.9 | **9.2** | 17.9 | 17.2 | **16.4** |
| GHI (len SOLETE) | 2 % | 61.7 | 54.9 | **54.1** | – | – | – |
| | 5 % | 50.9 | **31.3** | 33.0 | – | – | – |
| | 10 % | 36.0 | **17.0** | 17.4 | – | – | – |

## Uzol (1 paket za hodinu): % paketov

SoD = lepší z režimov independent / piggyback; siete = piggyback.

| Uzol | ε | SOLETE SoD | SOLETE MLP | SOLETE LSTM | Jena SoD | Jena MLP | Jena LSTM |
|---|---|---|---|---|---|---|---|
| T, RH, p (node3) | 2 % | **71.4** | 92.3 | 85.4 | 66.9 | 67.3 | **59.8** |
| | 5 % | 48.8 | 59.1 | **48.5** | 39.0 | 31.4 | **29.8** |
| | 10 % | 30.9 | 26.2 | **20.4** | 20.9 | **13.4** | 18.6 |
| T, RH, p, vietor (node4w) | 2 % | **84.8** | 97.9 | 93.0 | 86.6 | 89.4 | **84.6** |
| | 5 % | **56.7** | 73.7 | 59.7 | 57.2 | 54.2 | **50.5** |
| | 10 % | 34.1 | 33.1 | **25.2** | 30.9 | **24.8** | 25.8 |
| T, RH, p, GHI (node4, referenčný) | 2 % | **85.7** | 97.0 | 92.8 | – | – | – |
| | 5 % | 71.9 | 72.5 | **63.2** | – | – | – |
| | 10 % | 54.3 | 35.5 | **31.6** | – | – | – |
| všetkých 5 (node5) | 2 % | **91.9** | 99.0 | 96.1 | – | – | – |
| | 5 % | 75.5 | 80.0 | **69.9** | – | – | – |
| | 10 % | 55.8 | 41.5 | **36.0** | – | – | – |

## Zhrnutie

- **SOLETE:** pri ε = 10 % vyhráva LSTM takmer všade (tlak ≈ SoD), pri ε = 5 % LSTM pri T, RH, GHI
  (vietor a tlak SoD), pri ε = 2 % SoD všade okrem GHI. Referenčný uzol pri 10 %: SoD 54.3 → LSTM 31.6 %.
- **Jena** (6.4× viac tréningových dát): siete porážajú SoD pri teplote a vlhkosti **aj pri ε = 2 %**;
  vietor ≈ SoD; tlak: MLP mierne lepší ako SoD, LSTM slabý pri 5 a 10 %. Uzol T, RH, p, vietor:
  sieť lepšia pri všetkých ε (2 %: 84.6 vs 86.6, 10 %: 24.8 vs 30.9).
- Živý beh na ESP32-S3 doma (SOLETE, hourly DPS, ε = 10 %): 0 porušení ε, 69/69 CRC sync OK,
  tx zhodné bit po bite so `sensor_sim.py --offline`; tlak po pretrénovaní 2.1 % (predtým 100 %).
