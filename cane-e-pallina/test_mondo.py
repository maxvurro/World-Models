import torch

from mondo import SUOLO, VELOCITA_CANE, disegna, lancia


def test_la_pallina_tocca_terra_quando_dichiarato():
    stati, _, caduta = lancia(500, 20, torch.Generator().manual_seed(0))
    y = stati[torch.arange(500), caduta, 1]
    assert y.max() < 0.08 and (stati[..., 1] >= 0).all()


def test_il_cane_non_supera_la_velocita_massima():
    stati, _, _ = lancia(500, 20, torch.Generator().manual_seed(0))
    assert stati[..., 2].diff(dim=1).abs().max() <= VELOCITA_CANE + 1e-6


def test_solo_l_erba_cambia_fra_due_disegni_dello_stesso_istante():
    gen = torch.Generator().manual_seed(0)
    s = torch.tensor([[0.5, 0.5, 0.2]])
    a, b = disegna(s, gen), disegna(s, gen)
    assert torch.equal(a[..., :SUOLO, :], b[..., :SUOLO, :])
    assert not torch.equal(a[..., SUOLO:, :], b[..., SUOLO:, :])


def test_visibile_toglie_solo_la_pallina():
    s = torch.tensor([[0.5, 0.5, 0.2]])
    con = disegna(s, torch.Generator().manual_seed(0))
    senza = disegna(s, torch.Generator().manual_seed(0), torch.tensor([False]))
    diversi = (con != senza).any(1).sum()
    assert 0 < diversi < 25
