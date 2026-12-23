"""Il prato: una pallina lanciata, un cane che corre, un'erba che cambia a caso.

Le coordinate vanno da 0 a 1. Lo stato di ogni istante è (pallina_x, pallina_y, cane_x).
L'erba è rumore puro, diverso a ogni fotogramma: nessuno la può prevedere, e il modello
deve imparare a ignorarla.
"""

import torch

LATO = 32            # le immagini sono 32x32 pixel
GRAVITA = 0.02
VELOCITA_CANE = 0.035  # spazio massimo percorso dal cane in un istante: troppo poco per vincere inseguendo
SUOLO = 25            # riga di pixel da cui comincia l'erba


def lancia(n, passi, gen, azioni=None):
    """Simula n lanci. Restituisce stati (n, passi, 3), azioni (n, passi, 1) e istante di caduta."""
    r = lambda a, b: a + (b - a) * torch.rand(n, generator=gen)
    x, y = r(0.0, 0.1), torch.zeros(n)
    vy = r(0.12, 0.16)
    caduta = (2 * vy / GRAVITA).round().long()
    vx = (r(0.25, 0.95) - x) / (2 * vy / GRAVITA)
    cane = r(0.05, 0.95)
    if azioni is None:  # il cane di addestramento corre a caso, cambiando idea ogni tanto
        blocchi = 2 * torch.rand(n, passi // 4 + 1, generator=gen) - 1
        azioni = blocchi.repeat_interleave(4, dim=1)[:, :passi]
    stati = []
    for t in range(passi):
        stati.append(torch.stack([x, y, cane], -1))
        x, y, vx, vy = passo_pallina(x, y, vx, vy)
        cane = passo_cane(cane, azioni[:, t])
    return torch.stack(stati, 1), azioni.unsqueeze(-1), caduta


def passo_pallina(x, y, vx, vy):
    x, y, vy = x + vx, y + vy - GRAVITA / 2, vy - GRAVITA
    tocca = y < 0
    y, vy = torch.where(tocca, -0.6 * y, y), torch.where(tocca, -0.6 * vy, vy)
    vx = torch.where(tocca, 0.8 * vx, vx)
    fuori = x > 1
    return torch.where(fuori, 2 - x, x), y, torch.where(fuori, -vx, vx), vy


def passo_cane(cane, azione):
    return (cane + VELOCITA_CANE * azione.clamp(-1, 1)).clamp(0.05, 0.95)


def disegna(stati, gen, visibile=None):
    """Stati (..., 3) -> immagini (..., 3, 32, 32) fra 0 e 1. visibile=False nasconde la pallina."""
    forma = stati.shape[:-1]
    s = stati.reshape(-1, 3)
    n = s.shape[0]
    righe = torch.arange(LATO).view(1, LATO, 1).float()
    colonne = torch.arange(LATO).view(1, 1, LATO).float()
    img = torch.empty(n, 3, LATO, LATO)
    img[:] = torch.tensor([0.65, 0.82, 0.95]).view(1, 3, 1, 1)
    erba = 0.35 + 0.45 * torch.rand(n, LATO - SUOLO, LATO, generator=gen)
    img[:, :, SUOLO:] = torch.stack([0.3 * erba, erba, 0.2 * erba], 1)

    def dipingi(maschera, colore):
        c = torch.tensor(colore).view(1, 3, 1, 1)
        m = maschera.unsqueeze(1)
        img.mul_(1 - m).add_(m * c)

    bordo = lambda d: (d + 0.5).clamp(0, 1)  # bordi sfumati: la posizione si legge anche sotto il pixel
    cx = 2 + s[:, 2].view(-1, 1, 1) * (LATO - 5)
    dipingi(bordo(3 - (colonne - cx).abs()) * bordo(1.5 - (righe - (SUOLO - 1)).abs()), [0.45, 0.25, 0.1])
    px = 2 + s[:, 0].view(-1, 1, 1) * (LATO - 5)
    py = SUOLO - 2 - s[:, 1].view(-1, 1, 1) * (SUOLO - 4) / 0.7
    m = bordo(1.8 - ((colonne - px) ** 2 + (righe - py) ** 2).sqrt())
    if visibile is not None:
        m = m * visibile.reshape(-1, 1, 1).float()
    dipingi(m, [0.9, 0.1, 0.1])
    return img.view(*forma, 3, LATO, LATO)
