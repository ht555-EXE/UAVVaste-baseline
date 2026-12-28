import csv
import contextlib
import csv
import io

import torch
import torchvision
from torchvision.transforms import v2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader 
import json


from DetectionDataset import DetectionDataset, collate_fn

def _labels_getter(inp):
    target = inp[1]
    return (target["labels"], target["area"], target["iscrowd"])

train_transforms = v2.Compose([
    v2.ToImage(),
    v2.RandomPhotometricDistort(p=0.5),
    v2.RandomZoomOut(fill=0, side_range=(1.0, 2.0), p=0.5),
    # v2.RandomIoUCrop(),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.ClampBoundingBoxes(),
    v2.SanitizeBoundingBoxes(labels_getter=_labels_getter),
    v2.ToDtype(torch.float32, scale=True),
])

val_transforms = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


annotations_path="annotations/annotations.json"
base_coco = COCO(annotations_path)
all_image_ids = list(sorted(base_coco.imgs.keys()))

with open("annotations/train_val_test_distribution_file.json", "r") as f:
    split_data = json.load(f)

train_entries = set(split_data["train"])
val_entries = set(split_data["val"])
sample_entry = next(iter(train_entries))

train_ids = []
val_ids = []

for img_id in all_image_ids:
    if isinstance(sample_entry, int):
        identifier = img_id
    else:
        identifier = base_coco.loadImgs(img_id)[0]["file_name"]

    if identifier in train_entries:
        train_ids.append(img_id)
    elif identifier in val_entries:
        val_ids.append(img_id)

train_dataset = DetectionDataset(
    image_dir="images",
    annotations=annotations_path,
    transforms=train_transforms,
    image_ids=train_ids
)

val_dataset = DetectionDataset(
    image_dir="images",
    annotations=annotations_path,
    transforms=val_transforms,
    image_ids=val_ids
)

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

@torch.no_grad()
def evaluate_coco_map(model, data_loader, coco_gt, eval_img_ids, device):
    model.eval()
    detections = []

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            img_id = int(target["image_id"].item())
            boxes = output["boxes"].detach().cpu()
            scores = output["scores"].detach().cpu()
            labels = output["labels"].detach().cpu()

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box.tolist()
                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue
                detections.append({
                    "image_id": img_id,
                    "category_id": int(label.item()) - 1,  # undo +1 background offset
                    "bbox": [x1, y1, w, h],
                    "score": float(score.item()),
                })

    if not detections:
        return 0.0, 0.0

    # Silence pycocotools' verbose per-epoch stdout prints
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.imgIds = eval_img_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    map_50_95 = float(coco_eval.stats[0])
    map_50 = float(coco_eval.stats[1])
    return map_50_95, map_50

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
best_val_map_50_95 = -1.0
epochs_no_improvement = 0

csv_path = "model_results.csv"
with open(csv_path, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "val_map_50", "val_map_50_95", "best_val_map_50_95", "epochs_no_improvement"])

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for step, (images, targets) in enumerate(data_loader, 1):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = torch.stack(list(loss_dict.values())).sum()

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        train_loss += losses.item()
        if step % 10 == 0 or step == len(data_loader):
            print(f"Epoch [{epoch + 1}/{num_epochs}] Step [{step}/{len(data_loader)}] - Loss: {losses.item():.4f}", flush=True)
            box_counts = [len(t["boxes"]) for t in targets]
            breakdown = {k: round(v.item(), 4) for k, v in loss_dict.items()}
            print(f"Step {step} | boxes={box_counts} | {breakdown}")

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

    val_map_50_95, val_map_50 = evaluate_coco_map(
        model, val_loader, val_dataset.coco, val_ids, device
    )

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] - "
        f"Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f} - "
        f"mAP@50: {val_map_50:.4f} - mAP@50:95: {val_map_50_95:.4f}"
    )

    if best_val_map_50_95 < val_map_50_95:
        best_val_map_50_95 = val_map_50_95
        epochs_no_improvement = 0
        torch.save(model.state_dict(), "fasterrcnn_best.pth")
        print(f"New best model saved (Val mAP@50:95: {best_val_map_50_95:.4f})")
    else:
        epochs_no_improvement += 1
        print(f"No improvement for {epochs_no_improvement}/{patience} epochs.")
        
    with open(csv_path, mode="a", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(
            [
                epoch + 1,
                round(avg_train_loss, 6),
                round(val_map_50, 6),
                round(val_map_50_95, 6),
                round(best_val_map_50_95, 6),
                epochs_no_improvement,
            ]
        )

    if epochs_no_improvement >= patience:
        print(f"Early stopping triggered at epoch {epoch + 1}.")
        break

    