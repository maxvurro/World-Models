"""Tre domande al modello addestrato. Scrive risultati-<pesi>.json e, con --gif, il filmato.

1. Che cosa ha tenuto e che cosa ha buttato?   un piccolo lettore cerca pallina, cane ed erba nell'identikit
2. Si stupisce se la pallina sparisce?         errore di previsione, istante per istante
3. Sa mandare il cane dove la pallina cadrà?   33 corse immaginate a ogni istante, si tiene la migliore
"""

import argparse
import json
from pathlib import Path

import torch

from modello import STORIA, carica
from mondo import SUOLO, VELOCITA_CANE, disegna, lancia, passo_cane

QUI = Path(__file__).parent
PRESA = 0.08      # distanza massima fra cane e pallina perché valga come presa
CORSE = 33        # velocità costanti provate a ogni istante


@torch.no_grad()
def codifica(m, img):
    piatte = img.flatten(0, 1)
    return torch.cat([m.encode({"pixels": p[None]})["emb"][0] for p in piatte.split(2000)]).view(*img.shape[:2], -1)


def sonda(x, y, passi=2000):
    """Lettore: una rete piccola che impara a ricavare y dall'identikit. Il modello del mondo resta congelato."""
    mx, sx, my, sy = x.mean(0), x.std(0) + 1e-8, y.mean(0), y.std(0)
    rete = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 128), torch.nn.GELU(),
        torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, y.shape[1]),
    )
    ott = torch.optim.AdamW(rete.parameters(), lr=2e-3, weight_decay=1e-2)
    piano = torch.optim.lr_scheduler.CosineAnnealingLR(ott, passi)
    x, y = (x - mx) / sx, (y - my) / sy
    for _ in range(passi):
        k = torch.randint(len(x), (512,))
        perdita = (rete(x[k]) - y[k]).pow(2).mean()
        ott.zero_grad()
        perdita.backward()
        ott.step()
        piano.step()
    rete.eval().requires_grad_(False)
    return lambda z: rete((z - mx) / sx) * sy + my


def r2(vero, letto):
    return (1 - (vero - letto).pow(2).sum(0) / (vero - vero.mean(0)).pow(2).sum(0)).tolist()


def che_cosa_tiene(m, gen):
    stati, _, _ = lancia(1200, 20, gen)
    img = disegna(stati, gen)
    emb = codifica(m, img).flatten(0, 1)
    erba = img[:, :, 1, SUOLO + 2:, 8:16].mean((-1, -2)).flatten()[:, None]  # un ciuffo che il cane non copre mai
    y = torch.cat([stati.flatten(0, 1), erba], 1)
    meta = 1000 * 20  # 1000 lanci per tarare il lettore, 200 mai visti per provarlo
    legge = sonda(emb[:meta], stati.flatten(0, 1)[:meta])
    cerca_erba = sonda(emb[:meta], erba[:meta])
    valori = torch.linalg.eigvalsh(torch.cov(emb.T)).clamp(min=0)
    letto = torch.cat([legge(emb[meta:]), cerca_erba(emb[meta:])], 1)
    return legge, {
        "dispersione_media": emb.std(0).mean().item(),
        "dimensioni_effettive": (valori.sum() ** 2 / valori.pow(2).sum().clamp(min=1e-30)).item(),
        "r2": dict(zip(["pallina_x", "pallina_y", "cane_x", "erba"], r2(y[meta:], letto))),
    }


@torch.no_grad()
def sorpresa(m, gen, n=300, quando=8):
    stati, azioni, _ = lancia(n, 14, gen)
    c_e = torch.ones(n, 14, dtype=torch.bool)
    sparita = c_e.clone()
    sparita[:, quando:] = False
    curve = {}
    for nome, vis in [("normale", c_e), ("sparisce", sparita)]:
        emb = codifica(m, disegna(stati, gen, vis))
        att = m.action_encoder(azioni)
        curve[nome] = torch.stack([
            (m.predict(emb[:, t - STORIA:t], att[:, t - STORIA:t])[:, -1] - emb[:, t]).pow(2).mean(-1)
            for t in range(STORIA, 14)
        ], 1)
    i = quando - STORIA
    prima, dopo = curve["normale"][:, i], curve["sparisce"][:, i]
    return {
        "istanti": list(range(STORIA, 14)),
        "normale": curve["normale"].mean(0).tolist(),
        "sparisce": curve["sparisce"].mean(0).tolist(),
        "rapporto_alla_sparizione": (dopo.mean() / prima.mean()).item(),
        "lanci_in_cui_l_errore_sale": (dopo > prima).float().mean().item(),
    }


@torch.no_grad()
def scegli(m, legge, img, fatte, orizzonte):
    """Immagina CORSE corse a velocità costante e restituisce la migliore, con il futuro previsto."""
    n = len(img)
    prove = torch.linspace(-1, 1, CORSE).view(1, CORSE, 1, 1).expand(n, -1, orizzonte, -1)
    piano = torch.cat([fatte[:, None].expand(-1, CORSE, -1, -1), prove], 2)
    # L'azione dell'istante presente è la prima da decidere: la storia ne contiene STORIA - 1.
    info = {"pixels": img[:, None].expand(-1, CORSE, -1, -1, -1, -1)}
    futuro = legge(m.rollout(info, piano, history_size=STORIA)["predicted_emb"])[:, :, STORIA:]
    cade = futuro[..., 1].argmin(-1, keepdim=True)
    distanza = (futuro[..., 2] - futuro[..., 0]).abs().gather(-1, cade)[..., 0]
    meglio = distanza.argmin(1)
    return prove[torch.arange(n), meglio, 0, 0], futuro[torch.arange(n), meglio]


@torch.no_grad()
def presa(m, legge, gen, n=200):
    base, azioni, caduta = lancia(n, 18, gen)
    chi = torch.arange(n)
    arrivo = base[chi, caduta, 0]
    esiti, tracce = {}, {}
    for nome in ["modello", "insegue", "a_caso", "fermo", "sa_gia_dove_cade"]:
        stati, fatte = base.clone(), azioni.clone()
        previsioni = []
        for t in range(STORIA - 1, 17):
            cane = stati[:, t, 2]
            if nome == "modello":
                img = disegna(stati[:, t - STORIA + 1:t + 1], gen)
                a, futuro = scegli(m, legge, img, fatte[:, t - STORIA + 1:t], max(1, 17 - t))
                previsioni.append(futuro)
            elif nome == "insegue":
                a = ((stati[:, t, 0] - cane) / VELOCITA_CANE).clamp(-1, 1)
            elif nome == "sa_gia_dove_cade":
                a = ((arrivo - cane) / VELOCITA_CANE).clamp(-1, 1)
            elif nome == "fermo":
                a = torch.zeros(n)
            else:
                a = fatte[:, t, 0]
            fatte[:, t, 0] = a
            stati[:, t + 1, 2] = passo_cane(cane, a)
        lontano = (stati[chi, caduta, 2] - arrivo).abs()
        esiti[nome] = lontano < PRESA
        tracce[nome] = (stati, previsioni)
    return esiti, tracce, caduta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pesi", default=str(QUI / "pesi" / "sigreg-0.09.pt"))
    p.add_argument("--lanci", type=int, default=1000)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--thread", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(a.thread)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(12345)  # lanci mai visti in addestramento
    m = carica(a.pesi)
    legge, tiene = che_cosa_tiene(m, gen)
    gen.manual_seed(2026)  # gli stessi lanci per ogni modello
    giri = [presa(m, legge, gen) for _ in range(a.lanci // 200)]
    _, tracce, caduta = giri[0]
    esiti = {k: torch.cat([g[0][k] for g in giri]) for k in giri[0][0]}
    scarto = esiti["modello"].float() - esiti["insegue"].float()
    esiti = {k: v.float().mean().item() for k, v in esiti.items()}
    esiti["lanci"] = a.lanci
    esiti["modello_meno_insegue"] = scarto.mean().item()
    esiti["errore_standard_dello_scarto"] = (scarto.std() / len(scarto) ** 0.5).item()
    tutto = {"tiene": tiene, "sorpresa": sorpresa(m, gen), "presa": esiti}
    fuori = QUI / f"risultati-{Path(a.pesi).stem}.json"
    fuori.write_text(json.dumps(tutto, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in tutto.items() if k != "sorpresa"}, indent=1, ensure_ascii=False))
    s = tutto["sorpresa"]
    print("sorpresa: errore x", round(s["rapporto_alla_sparizione"], 1), "| sale nel", s["lanci_in_cui_l_errore_sale"])
    if a.gif:
        from filmato import gira
        gira(tracce, caduta, QUI)
