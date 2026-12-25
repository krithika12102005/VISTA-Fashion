"""VISTA-Fashion web app."""
import gradio as gr
import numpy as np
import torch
from PIL import ImageDraw

from color import dominant_colours
from data import load
from detect import detect
from embed import embed
from model import load_model, score
from recommend import recommend

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
emb, items = load()
model = load_model(device=DEVICE)


def analyse(photo, single_item, wanted, material):
    if photo is None:
        return None, "Upload a photo first.", []
    photo = photo.convert("RGB")
    if single_item:  # a product photo: use the whole picture
        found = [{"slot": "item", "label": "uploaded item", "crop": photo,
                  "box": (0, 0, photo.width - 1, photo.height - 1)}]
    else:
        found = detect(photo)
    if not found:
        return photo, "No garment found. Try a clearer photo.", []

    boxed = photo.copy()
    draw = ImageDraw.Draw(boxed)
    lines = []
    for d in found:
        draw.rectangle(d["box"], outline="red", width=3)
        colours = ", ".join(f"{n} {s:.0%}" for n, s in dominant_colours(d["crop"])[:2])
        lines.append(f"- **{d['slot']}** ({d['label']}): {colours}")
    if material:
        lines.append(f"- Material (entered by you): {material}")

    vectors = embed([d["crop"] for d in found])
    if len(found) >= 2:
        value = float(score(model, [list(vectors)], emb, DEVICE)[0])
        lines.append(f"\n**Compatibility score: {value * 100:.0f} / 100**")
    else:
        lines.append("\nAt least two items are needed for a score.")

    keep = [v for d, v in zip(found, vectors) if d["slot"] != wanted]
    picks = recommend(model, keep, wanted, emb, items, shortlist=3000, device=DEVICE)
    gallery = [(f"data/thumbs/{items[i]['item_id']}.jpg",
                f"{items[i]['category'].split('|')[0]} ({s * 100:.0f})") for i, s in picks]
    return boxed, "\n".join(lines), gallery


demo = gr.Interface(
    fn=analyse,
    inputs=[
        gr.Image(type="pil", label="Outfit or clothing photo"),
        gr.Checkbox(label="This is a single product photo"),
        gr.Dropdown(["shoes", "bag", "outerwear", "top", "bottom", "dress",
                     "accessory"], value="shoes", label="Suggest me"),
        gr.Textbox(label="Material (optional)"),
    ],
    outputs=[gr.Image(label="Detected"), gr.Markdown(), gr.Gallery(label="Suggestions")],
    title="VISTA-Fashion",
)

if __name__ == "__main__":
    demo.launch(share=True)
