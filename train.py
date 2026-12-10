import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from predict import MODEL_FILE, WEIGHTS, make_model, read_photo

DATA = Path("data")
EPOCHS = 5
BATCH_SIZE = 16
DEVICE = torch.device("cuda")

class Photos(Dataset):
    def __init__(self, split):
        path = DATA / "annotations" / f"panoptic_{split}.json"
        data = json.loads(path.read_bytes())
        categories = sorted(data["categories"], key=lambda c: c["id"])
        self.labels = [c["name"] for c in categories]
        indices = {c["id"]: i for i, c in enumerate(categories)}
        paths = {img["id"]: DATA / split / img["file_name"] for img in data["images"]}
        self.rows = []
        for ann in data["annotations"]:
            classes = {indices[seg["category_id"]] for seg in ann["segments_info"]}
            self.rows.append((paths[ann["image_id"]], sorted(classes)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, labels = self.rows[index]
        target = torch.zeros(len(self.labels))
        target[labels] = 1
        return read_photo(path), target

@torch.inference_mode()
def collect(model, batches):
    model.eval()
    scores, targets = [], []
    for photos, target in batches:
        scores.append(model(photos.to(DEVICE)).sigmoid().cpu())
        targets.append(target.bool())
    return torch.cat(scores), torch.cat(targets)

def metrics(scores, truth, threshold):
    predicted = scores >= threshold
    hits = (predicted & truth).sum().item()
    selected = predicted.sum().item()
    actual = truth.sum().item()
    precision = hits / max(selected, 1)
    recall = hits / max(actual, 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1

torch.manual_seed(42)
photos = Photos("train2017")
test_photos = Photos("val2017")
n_val = max(1, round(len(photos) * 0.1))
training, validation = random_split(photos, [len(photos) - n_val, n_val])
train = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True)
val = DataLoader(validation, batch_size=BATCH_SIZE)
test = DataLoader(test_photos, batch_size=BATCH_SIZE)
model = make_model(photos.labels, weights=WEIGHTS).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
loss_fn = nn.BCEWithLogitsLoss()
best_f1 = -1

print(f"Запуск обучения", flush=True)
for epoch in range(1, EPOCHS + 1):
    model.train()
    for batch, target in train:
        optimizer.zero_grad()
        logits = model(batch.to(DEVICE))
        loss = loss_fn(logits, target.to(DEVICE))
        loss.backward()
        optimizer.step()

    scores, truth = collect(model, val)
    thresholds = [step / 20 for step in range(1, 20)]
    threshold = max(thresholds, key=lambda t: metrics(scores, truth, t)[2])
    _, _, f1 = metrics(scores, truth, threshold)
    print(f"Эпоха {epoch}: val micro-F1 = {f1:.3f}, порог = {threshold:.2f}", flush=True)
    if f1 > best_f1:
        best_f1 = f1
        saved = dict(weights=model.state_dict(), labels=photos.labels, threshold=threshold)
        temporary = MODEL_FILE.with_suffix(".tmp")
        torch.save(saved, temporary)
        temporary.replace(MODEL_FILE)

saved = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
model.load_state_dict(saved["weights"])
scores, truth = collect(model, test)
precision, recall, f1 = metrics(scores, truth, saved["threshold"])
print(f"Тест: micro-precision = {precision:.3f}, micro-recall = {recall:.3f}, micro-F1 = {f1:.3f}")

