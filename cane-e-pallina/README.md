# Il cane e la pallina

*A LeWorldModel small enough to train on a laptop CPU, no dataset to download. English summary at the bottom.*

LeWorldModel si addestra su dati da scaricare e su una scheda grafica. Questo esempio usa le stesse classi
(`JEPA`, `ARPredictor`, `Embedder`, `SIGReg`, copiate senza modifiche in `lewm/`) in un mondo di 32x32 pixel: una pallina lanciata,
un cane che corre, un'erba che cambia a caso a ogni fotogramma. Il modello ha 474.644 parametri.

![Due lanci con la previsione del modello disegnata sul prato](cane-e-pallina.gif)

Pallini rossi: la strada già fatta dalla pallina. Pallini bianchi: quella che il modello si aspetta. Triangolo giallo: il
punto di caduta previsto. I due lanci sono il primo riuscito con una corsa lunga e il primo mancato, non i migliori.

## Come si usa

```bash
git clone https://github.com/maxvurro/World-Models.git
cd World-Models
pip install torch transformers einops pillow
python cane-e-pallina/addestra.py --passi 2000           # con SIGReg
python cane-e-pallina/addestra.py --sigreg 0 --passi 500 # senza: collassa
python cane-e-pallina/addestra.py --da cane-e-pallina/pesi/sigreg-0.09.pt --salto 8 --passi 800 --lotto 64 --lr 5e-4 --seme 1
python cane-e-pallina/misura.py --pesi cane-e-pallina/pesi/sigreg-0.09-salto-8.pt --gif
```

## Che cosa succede

1. `mondo.py` simula i lanci. Durante l'addestramento il cane corre a caso: nessuno gli dice che la pallina va presa.
2. `addestra.py` mostra al modello tre fotogrammi e le azioni del cane, e gli fa prevedere la descrizione (64 numeri)
   del fotogramma successivo. La perdita è quella di LeWorldModel: errore di previsione più SIGReg.
3. `misura.py` addestra una piccola rete che legge le posizioni dalla descrizione. È l'unico punto in cui servono
   le posizioni vere, e il modello non viene ritoccato.
4. A ogni istante il cane immagina 33 corse a velocità diverse, guarda con `JEPA.rollout` dove porterebbero e sceglie
   quella che lo lascia più vicino al punto in cui la pallina toccherà terra. Poi guarda di nuovo e ripete.

## Risultati

Misurati su 1.000 lanci mai visti, uguali per tutti (`risultati-*.json`).

| | senza SIGReg | LeWorldModel in miniatura | con previsione a 8 istanti |
|---|---|---|---|
| Pallina e cane rileggibili (R²: x, y, cane) | 0,08 / 0,11 / 0,31 | 1,00 / 0,91 / 1,00 | 0,99 / 0,85 / 1,00 |
| Erba rileggibile (R²) | 0,01 | -0,03 | -0,02 |
| Errore quando la pallina sparisce | x 1,0 | x 90 | x 86 |
| Prese | 16,6% | 43,7% | **56,0%** |

Per confronto: a caso 16,2%, fermo 18,7%, inseguendo la pallina 50,6%, sapendo già dove cade 83,5%.
Il vantaggio su chi insegue è di 5,4 punti, con errore standard 2,0.

Tempi su una CPU portatile, con altri programmi aperti: 16 minuti il primo addestramento, 10 il secondo.

### La miglioria rispetto al repository originale

LeWorldModel si addestra a prevedere un istante alla volta. Quando pianifica, però, deve prevederne molti di fila, e gli
errori si sommano. L'opzione `--salto 8` continua l'addestramento facendogli prevedere otto istanti a partire dalle sue
stesse previsioni. Lo spunto è di [RoboJEPA](https://arxiv.org/abs/2610.10515), che nella fase finale dell'addestramento
passa da 2 a 10 previsioni di fila.

## Limiti

- È un mondo giocattolo: due oggetti, una dimensione per il cane, fisica senza attrito dell'aria.
- Un solo addestramento per configurazione: un altro seme può dare numeri diversi.
- La prima versione leggeva le posizioni con una regressione lineare e il cane prendeva il 29% delle palline (200 lanci).
  L'altezza della pallina non è scritta in modo lineare, quindi il lettore è diventato una piccola rete, uguale per tutti.
- La velocità del cane è stata abbassata da 0,05 a 0,035 prima di misurare il modello addestrato, perché a 0,05 bastava
  inseguire la pallina (79% di prese).

## In English

A toy version of LeWorldModel: same unmodified classes, a 32x32 synthetic world (thrown ball, running dog, grass made
of pure noise), CPU-only training. `addestra.py` trains, `misura.py` probes the latent space, runs a
violation-of-expectation test (the ball vanishes) and lets the dog plan by imagining 33 runs at every step.

Based on [LeWorldModel](https://github.com/lucas-maes/le-wm) by Maes, Le Lidec, Scieur, LeCun and Balestriero. The files in
`lewm/` are theirs, unmodified, from commit `8edfeb3`, under their MIT license (`lewm/LICENSE`).
