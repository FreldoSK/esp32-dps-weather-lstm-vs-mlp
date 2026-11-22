# ESP32 DPS: LSTM vs MLP pre predikciu environmentálnych veličín

Porovnanie malých neurónových sietí (MLP a LSTM, int8 TFLite pre ESP32) pre **Dual Prediction Scheme (DPS)**.
Senzor aj prijímač majú rovnaký model. Senzor pošle meranie len vtedy, keď sa predikcia líši od skutočnosti o viac ako ε.
Cieľ je čo najmenej prenosov pri zaručenej presnosti ±ε.

- **Dáta:** SOLETE (DTU Risø), hodinové, `SOLETE_Pombo_60min.h5`. Split 70 / 15 / 15 % chronologicky.
  Výber modelu aj int8 kalibrácia idú len z train/val, test slúži iba na kontrolu.
- **Veličiny:** teplota, vlhkosť, tlak (snímač je pokazený, takmer konštantný), rýchlosť vetra, GHI.
- **Modely:** história 24 h → predikcia 24 h. MLP (7–13k param.) a LSTM (32 hid., 5–6k param.), torch → int8 TFLite.
- **Baseline:** persistence, sezónna persistence (24 h), klimatológia (len s časom).
- **ε:** 2 / 5 / 10 % rozsahu veličiny (0.1.–99.9. percentil trainu).

## Spustenie

```
.venv\Scripts\python compare_models.py --data <cesta>\SOLETE_Pombo_60min.h5 --seeds 0 1 2 3 4           # bez času
.venv\Scripts\python compare_models.py --data <cesta>\SOLETE_Pombo_60min.h5 --seeds 0 1 2 3 4 --clock   # s časom
```

- `compare_models.py`: dáta, tréning (torch, GPU ak je), export do ONNX, float vyhodnotenie, súhrn.
- `tf_convert.py`: beží ako samostatný proces. Robí TFLite f32/int8 (MLP cez onnx2tf, LSTM cez tf_keras, aby vznikol fused
  `UNIDIRECTIONAL_SEQUENCE_LSTM`) a ich vyhodnotenie.
- `--clock`: vstup obsahuje aj sin/cos hodiny a dňa v roku. Senzor musí poznať timestamp.
- Výstupy idú do `out/{clock,noclock}/<VELIČINA>/seedN/` a súhrn na koniec logu
  (`out_env_clock.log`, `out_env_noclock.log`).

Prostredie: Python 3.12, torch 2.15 (cu132), TensorFlow 2.19.1 + tf_keras, onnx2tf 2.6.9 (numpy < 2.2, protobuf < 6).

## Výsledky (VAL, int8, priemer 5 seedov)

tx % = podiel hodín, kedy senzor vysiela (menej je lepšie), pri ε = 2 / 5 / 10 %.

| veličina | najlepšia baseline | MLP s časom | LSTM s časom | LSTM bez času |
|---|---|---|---|---|
| Teplota | persistence 47.3 / 21.3 / 10.1 | 59.5 / 26.0 / 8.2 | **51.8 / 21.6 / 7.0** | 51.4 / 22.2 / 8.0 |
| Vlhkosť | persistence 57.4 / 41.5 / 27.0 | 81.3 / 57.6 / 32.9 | 78.4 / 52.4 / 27.0 | 74.2 / 46.3 / **22.6** |
| Vietor | persistence **60.9 / 30.2 / 13.3** | 73.5 / 43.9 / 18.7 | 68.6 / 36.9 / 14.6 | 64.5 / 32.6 / 13.6 |
| GHI | sezónna 24 h 51.4 / 42.9 / 32.2 | **59.4 / 36.9 / 21.8** | 63.3 / 38.8 / 22.5 | 62.2 / 43.4 / 28.9 |

Pri väčšom ε (LSTM s časom, ε = 20 %) sú prenosy takéto:

| veličina | LSTM | baseline | ε v jednotkách |
|---|---|---|---|
| Teplota | 1.7 % | 2.8 % | ±7.7 °C |
| Vlhkosť | 8.4 % | 11.4 % | ±14 % RH |
| Vietor | 3.2 % | 5.0 % | ±3 m/s |
| GHI | 8.3 % | 20.6 % | ±155 W/m² |

**Záver:**
- Pre nasadenie s časom vychádza najlepšie **LSTM s časom, int8** (10.9 kB, ~114k MAC na predikciu). Je lepší ako MLP
  pri teplote, vlhkosti a vetre a najpresnejší pri 24h predpovedi.
- Oproti persistence jasne vyhráva pri GHI a pri voľnejšom ε (≥ 10 %).
- Pri ε = 2 % (teplota, vlhkosť, vietor) je lepšia obyčajná persistence.
- Pri vlhkosti a vetre je model s časom v DPS horší ako model bez času.
- int8 oproti float stráca najviac ~0.5 percentuálneho bodu tx.

Ďalší krok: reziduálny výstup (predikcia zmeny oproti poslednej hodnote) + scheduled sampling (tréning konzistentný s DPS).
