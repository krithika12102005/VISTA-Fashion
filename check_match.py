"""Do your stored vectors match what the app computes? Run after converting.

python check_match.py E:\\path\\to\\polyvore_outfits\\images
"""
import sys

import numpy as np
from PIL import Image

from data import load
from embed import embed

emb, items = load()
picks = np.random.default_rng(0).choice(len(items), min(20, len(items)), replace=False)
images = [Image.open(f"{sys.argv[1]}/{items[i]['item_id']}.jpg") for i in picks]
similarity = (embed(images) * emb[picks]).sum(1)
print(f"similarity: average {similarity.mean():.3f}, lowest {similarity.min():.3f}")
print("GOOD" if similarity.mean() > 0.97 else "MISMATCH: do not train yet")
