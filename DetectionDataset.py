import torch
from PIL import Image
from torchvision.transforms import functional as F
from pycocotools.coco import COCO
import os


class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, annotations, transforms=None):
        self.image_dir = image_dir
        self.annotations = annotations
        self.transforms = transforms
        self.coco = COCO(annotations)
        self.image_ids = list(sorted(self.coco.imgs.keys()))
    def __len__(self):
        return len(self.image_ids)
    def __getitem__(self, index):
        img_id = self.image_ids[index]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.image_dir, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x_min, y_min, w, h = ann["bbox"]
            if w > 0 and h > 0:
                boxes.append([x_min, y_min, x_min + w, y_min + h])
                labels.append(ann["category_id"])
                areas.append(ann["area"])
                iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) == 0:
            boxes = torch.zeros((0,4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        else:
            image = F.to_tensor(image)

        return image, target
    
def collate_fn(batch):
    return tuple(zip(*batch))