"""Rank catalogue items by how well they complete the user's outfit."""
import re

import numpy as np

from data import MAX_ITEMS
from model import score

# Checked in order: "dress shoes" must be shoes, "dress shirt" must be a top.
KEYWORDS = [
    ("shoes", r"shoes?|boots?|booties|sneakers?|sandals?|pumps?|flats|loafers?|oxfords?|heels"),
    ("bag", r"bags?|clutch(es)?|totes?|backpacks?|satchels?|wallets?"),
    ("outerwear", r"coats?|jackets?|blazers?|cardigans?|vests?|parkas?|capes?"),
    ("bottom", r"jeans|pants|trousers|shorts|skirts?|leggings?"),
    ("top", r"tops?|shirts?|t-shirts?|tees?|blouses?|sweaters?|sweatshirts?|hoodies?|tunics?|polos?|camisoles?"),
    ("dress", r"dress(es)?|gowns?|jumpsuits?|rompers?"),
    ("accessory", r"hats?|caps?|beanies?|belts?|scarves|scarf|sunglasses|eyeglasses|watch(es)?|ties?|necklaces?|earrings?|bracelets?|rings?|jewelry|gloves"),
]


# Polyvore's own group names
SEMANTIC = {"tops": "top", "bottoms": "bottom", "shoes": "shoes", "bags": "bag",
            "outerwear": "outerwear", "all-body": "dress", "accessories": "accessory",
            "jewellery": "accessory", "hats": "accessory", "sunglasses": "accessory",
            "scarves": "accessory"}


def slot_of(category):
    text = category.lower().split("|")[0]
    if text in SEMANTIC:
        return SEMANTIC[text]
    for slot, pattern in KEYWORDS:
        if re.search(rf"\b({pattern})\b", text):
            return slot
    return "other"


def recommend(model, outfit_vectors, slot, emb, items, k=5, shortlist=None,
              device="cpu"):
    """Return (index, score) pairs for the best k items of the wanted slot."""
    candidates = [i for i, item in enumerate(items)
                  if slot_of(item["category"]) == slot]
    if not candidates:
        return []
    if shortlist and len(candidates) > shortlist:
        candidates = list(np.random.default_rng(0).choice(candidates, shortlist, False))
    context = list(outfit_vectors)[:MAX_ITEMS - 1]
    scores = score(model, [context + [emb[i]] for i in candidates], emb, device)
    picks, seen = [], []
    for j in np.argsort(-scores):
        i = int(candidates[j])
        if any(float(emb[i] @ emb[s]) > 0.95 for s in seen):
            continue  # skip near-identical products
        picks.append((i, float(scores[j])))
        seen.append(i)
        if len(picks) == k:
            break
    return picks


def fill_in_the_blank(model, outfit_vectors, choice_vectors, device="cpu"):
    outfits = [list(outfit_vectors) + [c] for c in choice_vectors]
    scores = score(model, outfits, np.zeros((1, 512), np.float32), device)
    return int(scores.argmax()), scores
