"""Addestra il modello del mondo guardando lanci a caso. Nessuna etichetta, nessun premio.

    python cane-e-pallina/addestra.py                 # con SIGReg, come LeWorldModel
    python cane-e-pallina/addestra.py --sigreg 0      # senza: il modello collassa?

La miglioria: LeWorldModel impara a prevedere un istante alla volta, e su un piano lungo gli errori si sommano.
Con --salto il modello continua l'addestramento prevedendo più istanti di fila, ciascuno a partire dalle proprie
previsioni, come farà quando dovrà pianificare (lo spunto viene da RoboJEPA, arXiv 2610.10515).

    python cane-e-pallina/addestra.py --da cane-e-pallina/pesi/sigreg-0.09.pt --salto 8 --passi 800 --lotto 64 --lr 5e-4 --seme 1
"""

import argparse
import math
import time
from pathlib import Path

import torch

from modello import STORIA, costruisci
from mondo import disegna, lancia
from module import SIGReg

p = argparse.ArgumentParser()
p.add_argument("--sigreg", type=float, default=0.09)
p.add_argument("--passi", type=int, default=2000)
p.add_argument("--lotto", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seme", type=int, default=0)
p.add_argument("--thread", type=int, default=5)
p.add_argument("--uscita", default=None)
p.add_argument("--salto", type=int, default=1, help="istanti previsti di fila")
p.add_argument("--da", default=None, help="pesi da cui ripartire")
a = p.parse_args()

torch.set_num_threads(a.thread)
torch.manual_seed(a.seme)
gen = torch.Generator().manual_seed(a.seme)
modello, sigreg = costruisci(), SIGReg(num_proj=256)
if a.da:
    modello.load_state_dict(torch.load(a.da, weights_only=True))
print(f"parametri: {sum(q.numel() for q in modello.parameters()):,}")
ottimizzatore = torch.optim.AdamW(modello.parameters(), lr=a.lr, weight_decay=1e-3)
riscaldo = max(1, a.passi // 20)
piano = torch.optim.lr_scheduler.LambdaLR(
    ottimizzatore,
    lambda i: min((i + 1) / riscaldo, 0.5 * (1 + math.cos(math.pi * i / a.passi))),
)

stati, azioni, _ = lancia(20000, 24, gen)
inizio = time.time()
for i in range(a.passi):
    chi = torch.randint(len(stati), (a.lotto,), generator=gen)
    da = torch.randint(25 - STORIA - a.salto, (a.lotto, 1), generator=gen) + torch.arange(STORIA + a.salto)
    info = {
        "pixels": disegna(stati[chi[:, None], da], gen),
        "action": azioni[chi[:, None], da],
    }
    # Le due sole voci della perdita di LeWorldModel (vedi lejepa_forward in train.py, nel repository originale)
    info = modello.encode(info)
    emb = info["emb"]
    att = info["act_emb"]
    previsto = modello.predict(emb[:, :STORIA], att[:, :STORIA])
    errore = (previsto - emb[:, 1:STORIA + 1]).pow(2).mean()
    if a.salto > 1:
        fila = torch.cat([emb[:, :STORIA], previsto[:, -1:]], 1)
        for t in range(STORIA + 1, STORIA + a.salto):
            nuovo = modello.predict(fila[:, -STORIA:], att[:, t - STORIA:t])[:, -1:]
            fila = torch.cat([fila, nuovo], 1)
        errore = errore + (fila[:, STORIA:] - emb[:, STORIA:]).pow(2).mean()
    dispersione = sigreg(emb.transpose(0, 1))
    perdita = errore + a.sigreg * dispersione
    ottimizzatore.zero_grad()
    perdita.backward()
    torch.nn.utils.clip_grad_norm_(modello.parameters(), 1.0)
    ottimizzatore.step()
    piano.step()
    if i % 100 == 0 or i == a.passi - 1:
        std = emb.detach().flatten(0, 1).std(0).mean()
        print(f"{i:5d}  errore {errore:.4f}  sigreg {dispersione:.2f}  std {std:.3f}  {time.time() - inizio:.0f}s", flush=True)

uscita = Path(a.uscita or Path(__file__).parent / "pesi" / f"sigreg-{a.sigreg:g}{f'-salto-{a.salto}' if a.salto > 1 else ''}.pt")
uscita.parent.mkdir(exist_ok=True)
torch.save(modello.state_dict(), uscita)
print("salvato", uscita)
