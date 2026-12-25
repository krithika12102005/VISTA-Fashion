"""CLIP ViT-B/32 image embeddings (512 numbers per garment)."""
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_processor = _model = None


def square(image: Image.Image):
    """Pad to a white square so CLIP's centre crop does not cut the garment."""
    image = image.convert("RGB")
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def embed(images):
    global _processor, _model
    if _model is None:
        _processor = CLIPImageProcessor.from_pretrained(NAME)
        _model = CLIPVisionModelWithProjection.from_pretrained(NAME).to(DEVICE).eval()
    inputs = _processor(images=[square(i) for i in images],
                        return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        vectors = _model(**inputs).image_embeds
    return F.normalize(vectors, dim=-1).cpu().numpy().astype("float32")
