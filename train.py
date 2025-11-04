from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from dataset import VOCDataset

import os
import shutil
import json
import csv
import argparse
import numpy as np
import torch
import torch.optim as optim

def collate_fn(batch):
    images, labels = [], []
    for img, lab in batch:
        images.append(img)
        labels.append(lab)
    return images, labels

def get_args():
    p = argparse.ArgumentParser(description="VOC Faster R-CNN Trainer")
    p.add_argument("--data_path", type=str, default="data/voc", help="VOC root")
    p.add_argument("--year", type=str, default="2012")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--image_size", type=int, default=416)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_path", type=str, default="tensorboard/pascal_voc")
    p.add_argument("--save_path", type=str, default="trained_models")
    p.add_argument("--checkpoint", type=str, default=None)
    return p.parse_args()

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transforms identical to user's originals
    from torchvision.transforms import Compose, Resize, ColorJitter, ToTensor, Normalize
    train_tfm = Compose([
        Resize((args.image_size, args.image_size)),
        ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.05),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tfm = Compose([
        Resize((args.image_size, args.image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_set = VOCDataset(root=args.data_path, year=args.year, image_set="train", download=False, transform=train_tfm)
    val_set   = VOCDataset(root=args.data_path, year=args.year, image_set="val",   download=False, transform=val_tfm)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,  drop_last=True,
                              num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False, drop_last=False,
                              num_workers=args.num_workers, collate_fn=collate_fn)

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
                                              trainable_backbone_layers=6)
    in_ch = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_ch, num_classes=len(train_set.categories))
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    # Logging dirs
    if os.path.isdir(args.log_path):
        shutil.rmtree(args.log_path)
    os.makedirs(args.log_path, exist_ok=True)

    os.makedirs(args.save_path, exist_ok=True)

    writer = SummaryWriter(args.log_path)

    # Save class names once
    with open(os.path.join(args.save_path, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(train_set.categories, f, ensure_ascii=False, indent=2)

    best_map = -1.0

    for epoch in range(args.epochs):
        # -------- Train --------
        model.train()
        train_losses = []
        min_train_loss = float("inf")
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", colour="cyan")
        for it, (images, labels) in enumerate(pbar):
            images = [img.to(device) for img in images]
            targets = [{"boxes": lab["boxes"].to(device), "labels": lab["labels"].to(device)} for lab in labels]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            l = loss.item()
            train_losses.append(l)
            if l < min_train_loss:
                min_train_loss = l

            avg_loss = float(np.mean(train_losses))
            pbar.set_postfix({"loss_avg": f"{avg_loss:.4f}", "loss_min": f"{min_train_loss:.4f}"})
            global_step = epoch * len(train_loader) + it
            writer.add_scalar("Train/Loss_Iter", l, global_step)

        # Epoch-level loss stats
        avg_loss_epoch = float(np.mean(train_losses)) if train_losses else float("nan")
        writer.add_scalar("Train/Loss_Epoch_Avg", avg_loss_epoch, epoch)
        writer.add_scalar("Train/Loss_Epoch_Min", min_train_loss, epoch)
        print(f"[Epoch {epoch+1}] Train avg loss: {avg_loss_epoch:.4f} | Train min loss: {min_train_loss:.4f}")

        # -------- Eval --------
        model.eval()
        metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validate", colour="purple"):
                images = [img.to(device) for img in images]
                targets = [{"boxes": lab["boxes"].to(device), "labels": lab["labels"].to(device)} for lab in labels]
                preds = model(images)
                metric.update(preds, targets)

        res = metric.compute()  # dict of tensors
        # Convert tensors to plain python types
        metrics = {}
        for k, v in res.items():
            if isinstance(v, torch.Tensor):
                try:
                    metrics[k] = v.item()
                except Exception:
                    metrics[k] = v.tolist()
            else:
                metrics[k] = v

        # Print & TensorBoard
        m = float(metrics.get("map", float("nan")))
        m50 = float(metrics.get("map_50", float("nan")))
        m75 = float(metrics.get("map_75", float("nan")))
        print(f"[Epoch {epoch+1}] mAP: {m:.4f} | mAP@0.5: {m50:.4f} | mAP@0.75: {m75:.4f}")
        writer.add_scalar("Val/mAP",    m,   epoch)
        writer.add_scalar("Val/mAP50",  m50, epoch)
        writer.add_scalar("Val/mAP75",  m75, epoch)

        # Persist epoch metrics (JSONL): include train loss stats
        with open(os.path.join(args.save_path, "metrics.jsonl"), "a", encoding="utf-8") as fjson:
            rec = {"epoch": epoch + 1,
                   "train_loss_avg": avg_loss_epoch,
                   "train_loss_min": min_train_loss,
                   **metrics}
            fjson.write(json.dumps(rec) + "\n")

        # Append CSV (compact): include train loss stats
        csv_path = os.path.join(args.save_path, "results.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
            w = csv.writer(fcsv)
            if write_header:
                w.writerow(["epoch", "train_loss_avg", "train_loss_min", "map", "map_50", "map_75", "map_small", "map_medium", "map_large"])
            w.writerow([epoch + 1,
                        avg_loss_epoch,
                        min_train_loss,
                        float(metrics.get("map", float("nan"))),
                        float(metrics.get("map_50", float("nan"))),
                        float(metrics.get("map_75", float("nan"))),
                        float(metrics.get("map_small", float("nan")) if metrics.get("map_small") is not None else float("nan")),
                        float(metrics.get("map_medium", float("nan")) if metrics.get("map_medium") is not None else float("nan")),
                        float(metrics.get("map_large", float("nan")) if metrics.get("map_large") is not None else float("nan"))
                        ])

        # Save checkpoints
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, os.path.join(args.save_path, "last.pt"))
        if m > best_map:
            torch.save(checkpoint, os.path.join(args.save_path, "best.pt"))
            best_map = m

    writer.close()

if __name__ == "__main__":
    args = get_args()
    main(args)
