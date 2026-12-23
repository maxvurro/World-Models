"""Disegna due lanci, uno riuscito e uno mancato, con la previsione del modello sopra il prato vero.

Non sono scelti a occhio: sono il primo lancio preso in cui il cane deve correre parecchio e il primo mancato.
"""

import torch
from PIL import Image, ImageDraw, ImageFont

from mondo import LATO, disegna

Z = 18               # ingrandimento
SOPRA, SOTTO = 62, 74  # fasce per le scritte
PRESA = 0.08
BLU, GIALLO, BIANCO, ROSSO = (28, 34, 46), (255, 214, 64), (255, 255, 255), (214, 40, 40)


def carattere(corpo, grassetto=False):
    for nome in (["segoeuib.ttf", "DejaVuSans-Bold.ttf"] if grassetto else ["segoeui.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(nome, corpo)
        except OSError:
            pass
    return ImageFont.load_default(corpo)


def px(x):
    return (2 + min(max(x, 0), 1) * (LATO - 5) + 0.5) * Z


def py(y):
    return SOPRA + (23 - max(y, 0) * 21 / 0.7 + 0.5) * Z


def quadro(pixel, stati, t, futuro, titolo, sotto, esito=None):
    lato = LATO * Z
    tela = Image.new("RGB", (lato, SOPRA + lato + SOTTO), BLU)
    prato = Image.fromarray((pixel.permute(1, 2, 0) * 255).byte().numpy()).resize((lato, lato), 0)
    tela.paste(prato, (0, SOPRA))
    d = ImageDraw.Draw(tela)
    for x, y, _ in stati[:t].tolist():  # la strada già fatta dalla pallina vera
        d.ellipse([px(x) - 4, py(y) - 4, px(x) + 4, py(y) + 4], fill=ROSSO)
    if futuro is not None and len(futuro):
        cade = int(futuro[:, 1].argmin())
        for x, y, _ in futuro[:cade].tolist():
            d.ellipse([px(x) - 7, py(y) - 7, px(x) + 7, py(y) + 7], fill=BIANCO, outline=BLU, width=2)
        x, y = px(futuro[cade, 0].item()), SOPRA + 25 * Z
        d.polygon([(x - 15, y + 34), (x + 15, y + 34), (x, y + 8)], fill=GIALLO, outline=BLU)
        testo, f = "previsione: cade qui", carattere(18, True)
        mezzo = d.textlength(testo, font=f) / 2
        cx = min(max(x, mezzo + 10), lato - mezzo - 10)
        d.rectangle([cx - mezzo - 6, y + 36, cx + mezzo + 6, y + 64], fill=BLU)
        d.text((cx, y + 50), testo, font=f, fill=GIALLO, anchor="mm")
    x, y, cane = stati[t].tolist()
    f = carattere(18, True)
    d.text((px(cane), SOPRA + 24.6 * Z), "cane", font=f, fill=BIANCO, anchor="mm")
    d.text((px(x) + 34, py(y) - 22), "pallina", font=f, fill=ROSSO, anchor="lm")
    d.text((lato / 2, SOPRA / 2), titolo, font=carattere(25, True), fill=esito or BIANCO, anchor="mm")
    d.text((lato / 2, SOPRA + lato + SOTTO / 2), sotto, font=carattere(20), fill=BIANCO, anchor="mm", align="center")
    return tela


def gira(tracce, caduta, cartella):
    gen = torch.Generator().manual_seed(7)
    stati, previsioni = tracce["modello"]
    n = torch.arange(len(stati))
    lontano = (stati[n, caduta, 2] - stati[n, caduta, 0]).abs()
    corsa = (stati[n, caduta, 2] - stati[:, 2, 2]).abs()
    preso = int(torch.nonzero((lontano < PRESA) & (corsa > 0.2))[0])
    mancato = int(torch.nonzero(lontano > 2 * PRESA)[0])
    quadri, durate = [], []

    def metti(q, ms):
        quadri.append(q)
        durate.append(ms)

    for numero, k in enumerate([preso, mancato], 1):
        img, s, fine = disegna(stati[k], gen), stati[k], int(caduta[k])
        for t in range(2):
            metti(quadro(img[t], s, t, None, f"Lancio {numero}: il modello guarda",
                         "Gli servono tre istanti per capire\ndove va la pallina rossa."), 900)
        for t in range(2, fine):
            futuro = previsioni[t - 2][k]
            passo = min(len(futuro), fine - t + 3)  # il primo rimbalzo previsto, non i successivi
            metti(quadro(img[t], s, t, futuro[:passo], f"Lancio {numero}: prevede e corre",
                         "Pallini bianchi: la strada che il modello si aspetta.\nA ogni istante la ricalcola e il cane si sposta."),
                  1500 if t == 2 else 650)
        buono = lontano[k] < PRESA
        metti(quadro(img[fine], s, fine, None, "Presa!" if buono else "Mancata",
                     "Il cane è arrivato dove la pallina è caduta." if buono else
                     "Il modello si aspettava la pallina più vicina\ne il cane è rimasto corto.",
                     (120, 230, 130) if buono else (255, 140, 120)), 2600)
    campione = Image.new("RGB", (quadri[0].width * 3, quadri[0].height))
    for i, q in enumerate([quadri[4], quadri[len(quadri) // 2 - 1], quadri[-1]]):
        campione.paste(q, (i * q.width, 0))
    tavola = campione.quantize(200)
    pronti = [q.quantize(palette=tavola, dither=0) for q in quadri]
    pronti[0].save(cartella / "cane-e-pallina.gif", save_all=True, append_images=pronti[1:], duration=durate, loop=0)
    quadri[6].save(cartella / "cane-e-pallina.png")
    return preso, mancato, lontano[[preso, mancato]].tolist()
