"""Route A: download Marqo/polyvore and save one CLIP vector per item."""
import csv
import os

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from embed import embed

os.makedirs("data/thumbs", exist_ok=True)
ds = load_dataset("Marqo/polyvore", split="data")
limit = int(os.environ.get("LIMIT", len(ds)))  # LIMIT=500 for a quick trial
vectors = []
with open("data/items.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["item_id", "outfit_id", "category"])
    for start in tqdm(range(0, limit, 128)):
        batch = ds[start:min(start + 128, limit)]
        vectors.append(embed(batch["image"]))
        for image, item_id, category in zip(batch["image"], batch["item_ID"],
                                            batch["category"]):
            # item_ID looks like <outfit id>_<position>
            writer.writerow([item_id, item_id.rsplit("_", 1)[0], category])
            thumb = image.convert("RGB")
            thumb.thumbnail((224, 224))
            thumb.save(f"data/thumbs/{item_id}.jpg", quality=85)
np.save("data/emb.npy", np.concatenate(vectors))
print("saved", limit, "items")
