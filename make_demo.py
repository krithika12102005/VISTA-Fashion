"""Copy a small catalogue into demo/ for hosting."""
import csv
import glob
import os
import shutil

import numpy as np

from data import load

emb, items = load()
keep = np.random.default_rng(0).choice(len(items), min(3000, len(items)), replace=False)
os.makedirs("demo/data/thumbs", exist_ok=True)
for path in glob.glob("*.py") + ["requirements.txt", "model.pt"]:
    shutil.copy(path, "demo")
np.save("demo/data/emb.npy", emb[keep])
with open("demo/data/items.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(items[0]))
    writer.writeheader()
    for i in keep:
        writer.writerow(items[i])
        shutil.copy(f"data/thumbs/{items[i]['item_id']}.jpg", "demo/data/thumbs")
print("demo/ is ready")
