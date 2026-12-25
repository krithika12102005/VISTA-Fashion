"""Fast checks that need no downloads. Run: python test_vista.py"""
import numpy as np
from PIL import Image

from color import dominant_colours
from data import Sampler
from model import Compatibility, score
from recommend import slot_of

assert dominant_colours(Image.new("RGB", (100, 100), (200, 20, 20)))[0][0] == "red"
assert dominant_colours(Image.new("RGB", (100, 100), (20, 40, 200)))[0][0] == "blue"
assert slot_of("Men's Dress Shoes") == "shoes"
assert slot_of("Men's Dress Shirts") == "top"
assert slot_of("Day Dresses") == "dress"
assert slot_of("Blazers") == "outerwear"

assert slot_of("bottoms|29") == "bottom"
assert slot_of("all-body|3") == "dress"

items = [{"category": str(i % 4)} for i in range(400)]
test = [list(range(i, i + 4)) for i in range(0, 400, 4)]
context, choices = Sampler(items, test).fitb(test[0])
assert len(choices) == 4 and len(context) == len(test[0]) - 1

emb = np.random.default_rng(0).normal(size=(400, 512)).astype("float32")
model = Compatibility()
a = score(model, [[0, 1, 2]], emb)
b = score(model, [[2, 0, 1]], emb)
assert np.allclose(a, b, atol=1e-5), "order of items must not matter"
print("All checks passed")
