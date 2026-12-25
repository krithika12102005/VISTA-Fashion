"""Outfit compatibility model: a small Transformer over a set of garments."""
import numpy as np
import torch
from torch import nn

from data import MAX_ITEMS


class Compatibility(nn.Module):
    def __init__(self, dim=512, width=256, heads=8, layers=3, dropout=0.2):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dim, width), nn.LayerNorm(width))
        self.token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout,
                                           batch_first=True, norm_first=True)
        # No positional encoding: an outfit is a set, so order must not matter.
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x, padding):
        """x: (batch, items, dim). padding: True where there is no item."""
        h = self.project(x)
        h = torch.cat([self.token.expand(len(x), -1, -1), h], 1)
        keep = torch.zeros(len(x), 1, dtype=torch.bool, device=x.device)
        h = self.encoder(h, src_key_padding_mask=torch.cat([keep, padding], 1))
        return self.head(h[:, 0]).squeeze(-1)


def to_batch(outfits, emb, device):
    x = np.zeros((len(outfits), MAX_ITEMS, emb.shape[1]), np.float32)
    padding = np.ones((len(outfits), MAX_ITEMS), bool)
    for row, outfit in enumerate(outfits):
        vectors = [emb[i] if isinstance(i, (int, np.integer)) else i
                   for i in outfit][:MAX_ITEMS]
        x[row, :len(vectors)] = vectors
        padding[row, :len(vectors)] = False
    return torch.from_numpy(x).to(device), torch.from_numpy(padding).to(device)


@torch.no_grad()
def score(model, outfits, emb, device="cpu", batch=512):
    """Compatibility from 0 to 1. Items may be catalogue indexes or vectors."""
    model.eval()
    out = []
    for s in range(0, len(outfits), batch):
        x, p = to_batch(outfits[s:s + batch], emb, device)
        out.append(torch.sigmoid(model(x, p)).cpu().numpy())
    return np.concatenate(out)


def load_model(path="model.pt", device="cpu"):
    model = Compatibility().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
