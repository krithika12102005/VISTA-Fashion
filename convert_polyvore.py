"""Build data/ for VISTA from Polyvore Outfits and existing CLIP chunks.

python convert_polyvore.py --chunks E:\\path\\to\\chunks --polyvore E:\\path\\to\\polyvore_outfits
"""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

ID_KEYS = ("item_ids", "ids", "item_id", "product_ids")
VEC_KEYS = ("embeddings", "embedding", "features", "vectors", "emb")


def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype="float32").reshape(-1)


def pairs(obj):
    """(id, vector) pairs from {ids, embeddings} or {id: vector}."""
    ids = next((obj[k] for k in ID_KEYS if k in obj), None)
    vecs = next((obj[k] for k in VEC_KEYS if k in obj), None)
    if ids is not None and vecs is not None:
        assert len(ids) == len(vecs), "ids and embeddings differ in length"
        return zip(ids, vecs)
    return obj.items()


def read_chunk(path):
    """Only run this on files you made yourself: pickle files can run code."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as z:
            return list(pairs(dict(z)))
    if path.suffix in (".pt", ".pth"):
        import torch
        return list(pairs(torch.load(path, map_location="cpu", weights_only=False)))
    if path.suffix in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            return list(pairs(pickle.load(f)))
    # .npy with its ids in a sibling file
    stem = path.stem
    names = [stem + "_ids", stem.replace("embeddings", "ids"), stem.replace("emb", "ids"), stem]
    for name in names:
        for ext in (".json", ".npy"):
            other = path.with_name(name + ext)
            if other.exists() and other != path:
                ids = (json.loads(other.read_text()) if ext == ".json"
                       else np.load(other, allow_pickle=True))
                return list(zip(ids, np.load(path)))
    raise ValueError(f"no ids file found for {path.name}")


def read_embeddings(folder):
    files = sorted(p for p in Path(folder).rglob("*")
                   if p.suffix in (".npz", ".pt", ".pth", ".pkl", ".pickle", ".npy"))
    # skip .npy files that only hold ids
    files = [p for p in files if not (p.suffix == ".npy" and "id" in p.stem.lower().split("_"))
             and not (p.suffix == ".npy" and p.stem.lower().startswith("ids"))]
    assert files, f"no chunk files in {folder}"
    found = {}
    for path in files:
        try:
            for item_id, vector in read_chunk(path):
                if isinstance(item_id, bytes):
                    item_id = item_id.decode()
                vector = to_numpy(vector)
                assert vector.size == 512, f"vector has {vector.size} numbers, not 512"
                found[Path(str(item_id)).stem] = vector
        except Exception as error:
            raise SystemExit(f"Could not read {path}\n{type(error).__name__}: {error}")
    print(f"read {len(found)} embeddings from {len(files)} files")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--polyvore", required=True, help="has disjoint/, images/, metadata")
    ap.add_argument("--split", default="disjoint")
    ap.add_argument("--no-thumbs", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.polyvore), Path("data")
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    found = read_embeddings(args.chunks)
    meta = json.loads((root / "polyvore_item_metadata.json").read_text(encoding="utf-8"))

    index, outfits, missing = {}, {}, 0
    for split in ("train", "valid", "test"):
        raw = json.loads((root / args.split / f"{split}.json").read_text(encoding="utf-8"))
        outfits[split] = []
        for outfit in raw:
            row = []
            for item in outfit["items"]:
                item_id = str(item["item_id"])
                if item_id not in found:
                    missing += 1
                    continue
                row.append(index.setdefault(item_id, len(index)))
            if len(row) >= 3:
                outfits[split].append(row[:8])
        print(split, len(outfits[split]), "usable outfits")
    print("missing item occurrences:", missing)
    assert index, "no outfit item matched an embedding: check the ID format"

    ids = list(index)
    emb = np.stack([found[i] for i in ids])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(out / "emb.npy", emb)
    with open(out / "items.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "category"])
        for i in ids:
            m = meta[i]
            writer.writerow([i, f"{m.get('semantic_category', '')}|{m.get('category_id', '')}"])
    (out / "outfits.json").write_text(json.dumps(outfits))

    if not args.no_thumbs:
        for n, i in enumerate(ids, 1):
            target = out / "thumbs" / f"{i}.jpg"
            if not target.exists():
                image = Image.open(root / "images" / f"{i}.jpg").convert("RGB")
                image.thumbnail((224, 224))
                image.save(target, quality=85)
            if n % 10000 == 0:
                print("thumbnails", n, "/", len(ids))
    print("data/ is ready:", len(ids), "items")


if __name__ == "__main__":
    main()
