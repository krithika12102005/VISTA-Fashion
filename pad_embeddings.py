"""Make data/emb.npy match the app's white-square padding.

Square images are unchanged by padding, so only the others are re-embedded.
Run after convert_polyvore.py:
    python pad_embeddings.py E:\\path\\to\\polyvore_outfits\\images
    python pad_embeddings.py E:\\path\\to\\images --all     (re-embed everything)
Safe to stop and run again: it resumes.
"""
import argparse
import os
import shutil

import numpy as np
from PIL import Image

from data import load
from embed import embed

BATCH = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    emb, items = load()
    paths = [f"{args.images}/{x['item_id']}.jpg" for x in items]

    square = np.zeros(len(items), bool)
    for i, path in enumerate(paths):
        with Image.open(path) as image:  # reads only the header
            square[i] = image.width == image.height
    print(f"{len(items)} items: {square.sum()} square, {(~square).sum()} not square")

    if not os.path.exists("data/emb_original.npy"):
        shutil.copy("data/emb.npy", "data/emb_original.npy")
    original = np.load("data/emb_original.npy")

    if not args.all:
        # Square images must already match, or the old vectors cannot be reused.
        pool = np.flatnonzero(square)
        if len(pool) == 0:
            raise SystemExit("No square images to compare with. Run again with --all")
        picks = np.random.default_rng(0).choice(pool, min(32, len(pool)), replace=False)
        sims = (embed([Image.open(paths[i]) for i in picks]) * original[picks]).sum(1)
        print(f"square images, old vs new: average {sims.mean():.4f}, lowest {sims.min():.4f}")
        if sims.mean() < 0.99:
            raise SystemExit("Old vectors differ for another reason. Run again with --all")

    todo = np.arange(len(items)) if args.all else np.flatnonzero(~square)
    part = "data/emb_all.partial.npz" if args.all else "data/emb_pad.partial.npz"
    new, done = original.copy(), 0
    if os.path.exists(part):
        with np.load(part) as z:
            new, done = z["emb"], int(z["done"])
        print("resuming at", done)
    for n, start in enumerate(range(done, len(todo), BATCH), 1):
        rows = todo[start:start + BATCH]
        new[rows] = embed([Image.open(paths[i]) for i in rows])
        if n % 50 == 0:
            np.savez(part, emb=new, done=start + len(rows))
            print(start + len(rows), "/", len(todo))
    np.save("data/emb.npy", new)
    if os.path.exists(part):
        os.remove(part)
    print(f"data/emb.npy updated: {len(todo)} items re-embedded")


if __name__ == "__main__":
    main()
