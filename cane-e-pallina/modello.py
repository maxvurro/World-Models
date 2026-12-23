"""LeWorldModel in miniatura: stesse classi del repository originale (cartella lewm), misure ridotte per una CPU."""

import sys
from pathlib import Path

import torch
from transformers import ViTConfig, ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parent / "lewm"))
from jepa import JEPA  # noqa: E402
from module import MLP, ARPredictor, Embedder  # noqa: E402

STORIA = 3  # quanti istanti guarda prima di prevedere il successivo


def costruisci(dim=64, riquadro=8):
    vit = ViTModel(
        ViTConfig(
            image_size=32, patch_size=riquadro, hidden_size=dim, num_hidden_layers=3,
            num_attention_heads=4, intermediate_size=4 * dim,
        ),
        add_pooling_layer=False,
    )
    mlp = lambda: MLP(dim, 256, dim, norm_fn=torch.nn.BatchNorm1d)
    return JEPA(
        encoder=vit,
        predictor=ARPredictor(
            num_frames=STORIA, depth=3, heads=4, mlp_dim=256,
            input_dim=dim, hidden_dim=dim, dim_head=16,
        ),
        action_encoder=Embedder(input_dim=1, emb_dim=dim),
        projector=mlp(),
        pred_proj=mlp(),
    )


def carica(percorso):
    m = costruisci()
    m.load_state_dict(torch.load(percorso, weights_only=True))
    return m.eval()
