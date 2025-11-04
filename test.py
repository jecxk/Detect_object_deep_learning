from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN_MobileNet_V3_Large_FPN_Weights
import torch
import argparse
import cv2
import numpy as np
import time

def get_args():
    p = argparse.ArgumentParser(description="VOC Faster R-CNN Inference")
    p.add_argument("-i", "--image", type=str, default="test_images/1.jpg", help="path to test image")
    p.add_argument("-s", "--size", type=int, default=416, help="inference resize")
    p.add_argument("-t", "--conf_threshold", type=float, default=0.5, help="score threshold")
    p.add_argument("-c", "--checkpoint", type=str, default="trained_models/best.pt", help="path to checkpoint")
    return p.parse_args()

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    categories = [
        'background','aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair',
        'cow','diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor'
    ]

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    in_ch = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_ch, num_classes=len(categories))
    model.to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    # Read & preprocess image
    ori = cv2.imread(args.image)
    if ori is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    rgb = cv2.cvtColor(ori, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    inp = cv2.resize(rgb, (args.size, args.size)).astype(np.float32) / 255.0
    inp -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    inp /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = [torch.from_numpy(np.transpose(inp, (2, 0, 1))).to(device).float()]

    # Warmup
    with torch.no_grad():
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Measure latency/FPS
    N = 30
    t0 = time.time()
    with torch.no_grad():
        for _ in range(N):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    latency = (t1 - t0) / N
    fps = 1.0 / latency
    print(f"Latency (1 img): {latency*1000:.2f} ms | FPS: {fps:.2f}")

    # Single forward for drawing
    with torch.no_grad():
        preds = model(x)

    boxes = preds[0]["boxes"].detach().cpu().numpy()
    scores = preds[0]["scores"].detach().cpu().numpy()
    labels = preds[0]["labels"].detach().cpu().numpy()

    out = ori.copy()
    for box, score, lab in zip(boxes, scores, labels):
        if score < args.conf_threshold:
            continue
        xmin, ymin, xmax, ymax = box
        xmin = int(xmin / args.size * w)
        ymin = int(ymin / args.size * h)
        xmax = int(xmax / args.size * w)
        ymax = int(ymax / args.size * h)
        cv2.rectangle(out, (xmin, ymin), (xmax, ymax), (128, 0, 128), 2)
        cls_name = categories[int(lab)] if int(lab) < len(categories) else str(lab)
        cv2.putText(out, f"{cls_name} {score:.2f}", (xmin, max(0, ymin-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    cv2.imwrite("prediction.jpg", out)
    print("Saved to prediction.jpg")

if __name__ == "__main__":
    args = get_args()
    main(args)
