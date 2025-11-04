from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN_MobileNet_V3_Large_FPN_Weights
import torch
import cv2
import argparse
import numpy as np
import os, glob, csv, xml.etree.ElementTree as ET
from collections import defaultdict
import matplotlib.pyplot as plt

# ----------------- ARGUMENTS -----------------
def get_args():
    parser = argparse.ArgumentParser(description="Faster R-CNN test & evaluation (VOC)")
    # Mode 1: single image
    parser.add_argument("-i", "--image", type=str, default=None,
                        help="Đường dẫn 1 ảnh (nếu không dùng --images_dir)")
    # Mode 2: folder evaluation
    parser.add_argument("--images_dir", type=str, default=None,
                        help="Thư mục ảnh cần suy luận/đánh giá (jpg/png/jpeg)")
    parser.add_argument("--ann_dir", type=str, default=None,
                        help="Thư mục VOC Annotations (XML). Nếu đặt thì sẽ tính Precision/Recall/F1")
    parser.add_argument("-s", "--size", default=416, type=int)
    parser.add_argument("--score_threshold", default=0.5, type=float)
    parser.add_argument("--iou_threshold", default=0.5, type=float)
    parser.add_argument("-c", "--checkpoint", type=str, default="trained_models/last.pt",
                        help="Path tới checkpoint (state_dict)")

    parser.add_argument("--save_vis", action="store_true",
                        help="Lưu ảnh dự đoán (prediction_*.jpg) cho images_dir")
    parser.add_argument("--out_csv", type=str, default="per_class_metrics.csv",
                        help="File CSV lưu metrics per-class (khi có ann_dir)")

    # Tên lớp VOC (giữ nguyên theo code gốc của bạn)
    return parser.parse_args()

# ----------------- CONSTANTS -----------------
CATEGORIES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
              'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
              'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

# ----------------- IOU & XML -----------------
def box_iou_xyxy(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)

def load_voc_xml(xml_path, class_to_idx):
    """Trả: boxes[N,4], labels[N] (1..C). Nếu không có -> mảng rỗng."""
    if not os.path.exists(xml_path):
        return np.zeros((0,4), np.float32), np.zeros((0,), np.int64)
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in class_to_idx:
            continue
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        boxes.append([x1, y1, x2, y2])
        labels.append(class_to_idx[name])
    if len(boxes) == 0:
        return np.zeros((0,4), np.float32), np.zeros((0,), np.int64)
    return np.array(boxes, np.float32), np.array(labels, np.int64)

# ----------------- HEATMAP -----------------
def save_heatmap(matrix, row_labels, col_labels, out_path,
                 title="Recall Matrix", vmin=0.0, vmax=1.0, fmt=".2f"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    H, W = matrix.shape
    fig, ax = plt.subplots(figsize=(max(8, W*0.5), max(6, H*0.4)))
    im = ax.imshow(matrix, cmap="magma", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("value", rotation=-90, va="bottom")
    ax.set_xticks(np.arange(W), labels=col_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(H), labels=row_labels)
    ax.set_xlabel("Predicted class (cột cuối = FN)")
    ax.set_ylabel("Ground-truth class")
    ax.set_title(title)
    thresh = (vmin + vmax) / 2.0
    for i in range(H):
        for j in range(W):
            val = matrix[i, j]
            ax.text(j, i, format(val, fmt),
                    ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# ----------------- EVAL FOLDER -----------------
def eval_folder(model, images_dir, ann_dir, size, score_thr, iou_thr, categories, device,
                save_vis=False, out_csv="per_class_metrics.csv"):
    # Exclude background (index 0) khi report
    class_names = categories[1:]
    C = len(class_names)
    name_to_idx = {n: i+1 for i, n in enumerate(class_names)}  # 1..C

    # Đếm TP/FP/FN theo class index (1..C)
    tp = np.zeros(C+1, dtype=np.int64)
    fp = np.zeros(C+1, dtype=np.int64)
    fn = np.zeros(C+1, dtype=np.int64)

    # Confusion-like matrix C x (C+1) — cột cuối là missed (FN)
    cm = np.zeros((C, C+1), dtype=np.int64)

    # lấy list ảnh
    exts = ("*.jpg","*.jpeg","*.png","*.bmp")
    image_paths = []
    for e in exts: image_paths += glob.glob(os.path.join(images_dir, e))
    image_paths.sort()

    model.eval()
    for img_path in image_paths:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape

        # preprocess
        resized = cv2.resize(img_rgb, (size, size))
        x = resized / 255.0
        x -= np.array([0.485, 0.456, 0.406])
        x /= np.array([0.229, 0.224, 0.225])
        x = [torch.from_numpy(np.transpose(x, (2, 0, 1))).to(device).float()]

        # predict
        with torch.no_grad():
            pred = model(x)[0]
        pb = pred["boxes"].detach().cpu().numpy()
        pl = pred["labels"].detach().cpu().numpy()
        ps = pred["scores"].detach().cpu().numpy()

        # map về size gốc
        sx, sy = w / size, h / size
        if len(pb):
            pb[:, [0, 2]] *= sx
            pb[:, [1, 3]] *= sy

        # lọc theo score và loại background
        keep = ps >= score_thr
        pb, pl, ps = pb[keep], pl[keep], ps[keep]
        mask = pl > 0
        pb, pl, ps = pb[mask], pl[mask], ps[mask]

        # ground truth
        gb, gl = np.zeros((0,4), np.float32), np.zeros((0,), np.int64)
        if ann_dir:
            base = os.path.splitext(os.path.basename(img_path))[0]
            xml = os.path.join(ann_dir, base + ".xml")
            gb, gl = load_voc_xml(xml, name_to_idx)  # boxes original size, labels 1..C

        # nếu có GT: tính TP/FP/FN + cm
        if len(gl) > 0:
            if len(pb) == 0:
                # tất cả là FN
                for c in gl:
                    fn[c] += 1
                    cm[c-1, C] += 1
            else:
                iou = box_iou_xyxy(gb, pb)
                gi, pj = np.where(iou >= iou_thr)
                pairs = []
                if len(gi):
                    order = np.argsort(iou[gi, pj])[::-1]
                    used_g, used_p = set(), set()
                    for k in order:
                        g, p = int(gi[k]), int(pj[k])
                        if g in used_g or p in used_p:
                            continue
                        # chỉ match nếu đúng lớp
                        if gl[g] == pl[p]:
                            pairs.append((g, p))
                            used_g.add(g); used_p.add(p)

                matched_g = set(g for g, _ in pairs)
                matched_p = set(p for _, p in pairs)

                # TP theo lớp (dựa trên GT)
                for g, p in pairs:
                    c = gl[g]
                    tp[c] += 1
                    cm[c-1, pl[p]-1] += 1  # GT row, Pred col

                # FP: detection không match
                for j in range(len(pl)):
                    if j not in matched_p:
                        fp[pl[j]] += 1
                        # không tăng ô nào trong cm theo lớp dự đoán (vì cm đang dựa GT hàng),
                        # FP sẽ được nhìn thấy gián tiếp qua recall thấp và counts log heatmap.

                # FN: GT không match
                for i in range(len(gl)):
                    if i not in matched_g:
                        fn[gl[i]] += 1
                        cm[gl[i]-1, C] += 1  # cột missed/FN

        # Lưu hình vẽ nếu cần
        if save_vis:
            for box, score, label in zip(pb, ps, pl):
                if score < score_thr: continue
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_bgr, f"{categories[int(label)]} {score:.2f}",
                            (x1, max(10, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
            out_path = os.path.join(os.path.dirname(img_path),
                                    f"prediction_{os.path.basename(img_path)}")
            cv2.imwrite(out_path, img_bgr)

    # per-class metrics
    per_class = []
    eps = 1e-9
    for c in range(1, C+1):
        P = tp[c] / max(tp[c] + fp[c], eps)
        R = tp[c] / max(tp[c] + fn[c], eps)
        F1 = 2 * P * R / max(P + R, eps)
        per_class.append((categories[c], int(tp[c]), int(fp[c]), int(fn[c]), P, R, F1))

    # macro
    Pm = float(np.mean([x[4] for x in per_class])) if per_class else 0.0
    Rm = float(np.mean([x[5] for x in per_class])) if per_class else 0.0
    Fm = float(np.mean([x[6] for x in per_class])) if per_class else 0.0

    # recall matrix (row-normalized, gồm cột missed/FN)
    denom = cm.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1
    recall_matrix = cm.astype(np.float64) / denom

    # ---- Save CSVs ----
    headers = class_names + ["missed(FN)"]
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    # per-class metrics
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "TP", "FP", "FN", "precision", "recall", "f1"])
        for name, TP, FP, FN, P, R, F1 in per_class:
            w.writerow([name, TP, FP, FN, f"{P:.6f}", f"{R:.6f}", f"{F1:.6f}"])
        w.writerow([])
        w.writerow(["macro_avg", "", "", "", f"{Pm:.6f}", f"{Rm:.6f}", f"{Fm:.6f}"])

    # confusion-like counts
    with open("confusion_like_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow([""] + headers)
        for i, row in enumerate(cm):
            w.writerow([class_names[i]] + list(map(int, row)))

    # recall matrix
    with open("recall_matrix_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow([""] + headers)
        for i, row in enumerate(recall_matrix):
            w.writerow([class_names[i]] + [f"{x:.6f}" for x in row])

    # ---- Save heatmaps ----
    save_heatmap(recall_matrix, class_names, headers,
                 out_path="recall_matrix_test.png",
                 title="Recall Matrix (test)", vmin=0.0, vmax=1.0, fmt=".2f")

    counts = cm.astype(float)
    if counts.max() > 0:
        counts_vis = np.log1p(counts) / np.log(1 + counts.max())
    else:
        counts_vis = counts
    save_heatmap(counts_vis, class_names, headers,
                 out_path="confusion_like_test.png",
                 title="Counts (log-norm) test", vmin=0.0, vmax=1.0, fmt=".0f")

    print(f"\nSaved: {out_csv}, recall_matrix_test.csv, confusion_like_test.csv, "
          f"recall_matrix_test.png, confusion_like_test.png")
    print(f"Macro Precision={Pm:.4f}  Recall={Rm:.4f}  F1={Fm:.4f}")

    return per_class, (Pm, Rm, Fm), cm, recall_matrix

# ----------------- SINGLE IMAGE INFERENCE -----------------
def run_single_image(model, image_path, size, score_thr, device):
    ori = cv2.imread(image_path)
    if ori is None:
        print(f"Cannot read image: {image_path}")
        return
    rgb = cv2.cvtColor(ori, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    resized = cv2.resize(rgb, (size, size))
    x = resized / 255.0
    x -= np.array([0.485, 0.456, 0.406])
    x /= np.array([0.229, 0.224, 0.225])
    x = [torch.from_numpy(np.transpose(x, (2, 0, 1))).to(device).float()]
    with torch.no_grad():
        pred = model(x)[0]
    boxes = pred["boxes"].detach().cpu().numpy()
    labels = pred["labels"].detach().cpu().numpy()
    scores = pred["scores"].detach().cpu().numpy()

    sx, sy = w / size, h / size
    if len(boxes):
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy

    keep = scores >= score_thr
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    for box, score, label in zip(boxes, scores, labels):
        if label == 0:  # skip background
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(ori, (x1, y1), (x2, y2), (128, 0, 128), 2)
        cv2.putText(ori, f"{CATEGORIES[label]} {score:.2f}",
                    (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 0), 1)
    out = "prediction.jpg"
    cv2.imwrite(out, ori)
    print(f"Saved {out}")

# ----------------- MAIN -----------------
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_channels=model.roi_heads.box_predictor.cls_score.in_features,
        num_classes=len(CATEGORIES)
    )
    model.to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    # Mode: folder evaluation
    if args.images_dir is not None:
        per_class, macro, cm, rmat = eval_folder(
            model,
            images_dir=args.images_dir,
            ann_dir=args.ann_dir,
            size=args.size,
            score_thr=args.score_threshold,
            iou_thr=args.iou_threshold,
            categories=CATEGORIES,
            device=device,
            save_vis=args.save_vis,
            out_csv=args.out_csv
        )
    # Mode: single image
    elif args.image is not None:
        run_single_image(model, args.image, args.size, args.score_threshold, device)
    else:
        print("Hãy truyền --image hoặc --images_dir (và --ann_dir để tính metrics).")

if __name__ == "__main__":
    main()
