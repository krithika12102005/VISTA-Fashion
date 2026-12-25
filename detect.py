"""Find garments with YOLOS trained on Fashionpedia."""
import sys

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

NAME = "valentinafeve/yolos-fashionpedia"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Whole wearable items only. Parts such as sleeve, pocket or zipper are ignored.
SLOTS = {
    "shirt, blouse": "top", "top, t-shirt, sweatshirt": "top", "sweater": "top",
    "cardigan": "outerwear", "jacket": "outerwear", "vest": "outerwear",
    "coat": "outerwear", "cape": "outerwear",
    "pants": "bottom", "shorts": "bottom", "skirt": "bottom",
    "dress": "dress", "jumpsuit": "dress",
    "shoe": "shoes", "bag, wallet": "bag",
    "hat": "accessory", "glasses": "accessory", "belt": "accessory",
    "scarf": "accessory", "tie": "accessory", "watch": "accessory",
}

_processor = _model = None


def _load():
    global _processor, _model
    if _model is None:
        _processor = AutoImageProcessor.from_pretrained(NAME)
        _model = AutoModelForObjectDetection.from_pretrained(NAME).to(DEVICE).eval()


def detect(image: Image.Image, threshold=0.5):
    _load()
    image = image.convert("RGB")
    inputs = _processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = _model(**inputs)
    result = _processor.post_process_object_detection(
        outputs, threshold=threshold,
        target_sizes=torch.tensor([image.size[::-1]]))[0]
    found = []
    for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
        name = _model.config.id2label[label.item()]
        if name not in SLOTS:
            continue
        x0, y0, x1, y1 = [int(v) for v in box.tolist()]
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, image.width), min(y1, image.height)
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        found.append({"label": name, "slot": SLOTS[name], "score": float(score),
                      "box": (x0, y0, x1, y1), "crop": image.crop((x0, y0, x1, y1))})
    # Keep the most confident item in each slot (two shoes become one).
    best = {}
    for item in sorted(found, key=lambda d: -d["score"]):
        best.setdefault(item["slot"], item)
    return list(best.values())


if __name__ == "__main__":
    for d in detect(Image.open(sys.argv[1])):
        d["crop"].save(f"crop_{d['slot']}.png")
        print(d["slot"], "|", d["label"], "|", round(d["score"], 2), d["box"])
