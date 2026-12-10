import re
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1
MODEL_FILE = Path("keywords.pt")
preset = WEIGHTS.transforms()
transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=preset.interpolation, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(preset.mean, preset.std),
])

def read_photo(path):
    with Image.open(path) as photo:
        return transform(ImageOps.exif_transpose(photo).convert("RGB"))

def make_model(labels, weights=None):
    model = efficientnet_b0(weights=weights)
    inputs = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(inputs, len(labels))
    return model

def load_model():
    saved = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
    labels = saved["labels"]
    model = make_model(labels)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, labels, saved["threshold"]

def keyword(name):
    name = re.sub(r"(?:-(?:other|merged|stuff))+$", "", name)
    if name.startswith(("wall-", "floor-")):
        surface, material = name.split("-")
        return f"{material} {surface}"
    return name.replace("-", " ").replace("playingfield", "playing field")

@torch.inference_mode()
def predict(path, model, labels, threshold, show_scores=False):
    photo = read_photo(path).unsqueeze(0)
    scores = model(photo).sigmoid()[0].tolist()
    ranked = sorted(zip(scores, labels), reverse=True)
    words = []
    for score, label in ranked:
        if score >= threshold:
            word = keyword(label)
            if show_scores:
                word = f"{word} ({score:.3f})"
            words.append(word)
    return words

if __name__ == "__main__":
    folder = Path(__file__).parent / "photos"
    extensions = {".jpg", ".jpeg", ".png", ".webp"}

    photos = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    model, labels, threshold = load_model()
    for number, path in enumerate(photos, start=1):
        print(f"\n[{number}/{len(photos)}] {path.name}", flush=True)
        words = predict(path, model, labels, threshold, show_scores=True)
        print("Ключевые слова:", ", ".join(words) if words else "не найдены")
