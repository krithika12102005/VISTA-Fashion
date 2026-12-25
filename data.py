"""Outfits, splits and negative examples."""
import csv
import json
import random
from collections import defaultdict

import numpy as np

MAX_ITEMS = 8


def load(folder="data"):
    emb = np.load(f"{folder}/emb.npy")
    with open(f"{folder}/items.csv", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    assert len(items) == len(emb), "items.csv and emb.npy do not match"
    return emb, items


def split_outfits(items, folder="data"):
    """Use the official splits saved by convert_polyvore.py."""
    with open(f"{folder}/outfits.json", encoding="utf-8") as f:
        splits = json.load(f)
    return splits["train"], splits["valid"], splits["test"]


class Sampler:
    """Draws replacement items of the same category from one split only."""

    def __init__(self, items, outfits, seed=0):
        self.category = [i["category"] for i in items]
        self.rng = random.Random(seed)
        self.pool = [i for outfit in outfits for i in outfit]
        self.by_category = defaultdict(list)
        for i in self.pool:
            self.by_category[self.category[i]].append(i)

    def like(self, index, exclude=()):
        same = self.by_category[self.category[index]]
        for source in (same, self.pool):
            for _ in range(20):
                pick = self.rng.choice(source)
                if pick != index and pick not in exclude:
                    return pick
        return self.rng.choice(self.pool)

    def corrupt_all(self, outfit):
        return [self.like(i, outfit) for i in outfit]

    def corrupt_one(self, outfit):
        bad = list(outfit)
        k = self.rng.randrange(len(bad))
        bad[k] = self.like(bad[k], outfit)
        return bad

    def fitb(self, outfit):
        """One question: the outfit minus one item, four choices, answer first."""
        k = self.rng.randrange(len(outfit))
        context = outfit[:k] + outfit[k + 1:]
        choices = [outfit[k]]
        while len(choices) < 4:
            choices.append(self.like(outfit[k], outfit + choices))
        return context, choices
