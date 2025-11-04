import torch
from torchvision.datasets import VOCDetection
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

class VOCDataset(VOCDetection):
    def __init__(self, root, year="2012", image_set="train", download=False, transform=None):
        super().__init__(root=root, year=year, image_set=image_set, download=download, transform=transform)
        # 20 VOC classes + background at index 0
        self.categories = [
            'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
            'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
            'train', 'tvmonitor'
        ]

    def __getitem__(self, index):
        image, targets = super().__getitem__(index)

        # Original image size from annotation
        size_anno = targets["annotation"]["size"]
        old_h = int(size_anno["height"])
        old_w = int(size_anno["width"])

        # After transforms, image is tensor [C,H,W]
        _, new_h, new_w = image.shape

        # Handle object field can be dict (single object) or list
        objs = targets["annotation"].get("object", None)
        if objs is None:
            # Rare but possible: no objects
            empty = {
                "boxes": torch.empty((0, 4), dtype=torch.float32),
                "labels": torch.empty((0,), dtype=torch.long),
            }
            return image, empty
        if isinstance(objs, dict):
            objs = [objs]

        labels = []
        bboxes = []

        for obj in objs:
            label_name = obj["name"]
            # Some annotations can have stray whitespace / case
            label_name = str(label_name).strip().lower()
            if label_name not in self.categories:
                # Skip unknown labels defensively
                continue
            labels.append(self.categories.index(label_name))

            bbox = obj["bndbox"]
            xmin = int(float(bbox["xmin"]) / old_w * new_w)
            ymin = int(float(bbox["ymin"]) / old_h * new_h)
            xmax = int(float(bbox["xmax"]) / old_w * new_w)
            ymax = int(float(bbox["ymax"]) / old_h * new_h)
            bboxes.append([xmin, ymin, xmax, ymax])

        boxes_tensor = torch.as_tensor(bboxes, dtype=torch.float32) if bboxes else torch.empty((0, 4), dtype=torch.float32)
        labels_tensor = torch.as_tensor(labels, dtype=torch.long) if labels else torch.empty((0,), dtype=torch.long)

        out = {"boxes": boxes_tensor, "labels": labels_tensor}
        return image, out

if __name__ == "__main__":
    # Quick smoke test
    tfm = Compose([
        Resize((416, 416)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = VOCDataset(root="data/voc", year="2012", image_set="trainval", download=False, transform=tfm)
    img, target = ds[0]
    print(img.shape, target)
