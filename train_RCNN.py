import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader, Subset
import json


from DetectionDataset import DetectionDataset, collate_fn

full_dataset = DetectionDataset(
    image_dir="images",
    annotations="annotations/annotations.json"
)

with open("split.json", "r") as f:
    split_data = json.load(f)

train_entries = set(split_data["train"])
val_entries = set(split_data["val"])

train_indices = []
val_indices = []

sample_entry = next(iter(train_entries))

for index, img_id in enumerate(full_dataset.image_ids):
    if isinstance(sample_entry, int):
        identifier = img_id
    else:
        identifier = full_dataset.coco.loadImgs(img_id)[0]["file_name"]

    if identifier in train_entries:
        train_indices.append(index)
    elif identifier in val_entries:
        val_indices.append(index)

train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)

data_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn
)

print(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")

model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
num_classes = 2
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "mps")
model.to(device)

num_epochs = 200
patience = 25
optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
best_val_loss = float("inf")
epochs_no_improvement = 0

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = torch.stack(list(loss_dict.values())).sum()

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        train_loss += losses.item()

    val_loss = 0.0
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = torch.stack(list(loss_dict.values())).sum()
            val_loss += losses.item()

    avg_train_loss = train_loss / len(data_loader)
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improvement = 0
        torch.save(model.state_dict(), "fasterrcnn_best.pth")
        print(f"New best model saved (Val Loss: {best_val_loss:.4f})")
    else:
        epochs_no_improvement += 1
        print(f"No improvement for {epochs_no_improve}/{patience} epochs.")
        if epochs_no_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}.")
            break