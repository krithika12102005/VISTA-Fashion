import cv2, datasets, gradio, sklearn, torch, transformers

print("torch", torch.__version__, "| transformers", transformers.__version__)
print("GPU available:", torch.cuda.is_available())
