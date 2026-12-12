"""Core vision pipeline: lanes, objects, road segmentation, distance."""
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# Approximate real-world object heights (metres) for distance estimation
REAL_HEIGHT_M = {
    "person": 1.7, "bicycle": 1.2, "car": 1.5, "motorcycle": 1.4,
    "bus": 3.2, "truck": 3.0, "traffic light": 0.9, "stop sign": 0.75,
}
GROUPS = {
    "pedestrian": {"person"},
    "vehicle": {"car", "bus", "truck", "motorcycle", "bicycle"},
    "sign": {"stop sign", "traffic light"},
}
GROUP_COLOR = {"pedestrian": (0, 0, 255), "vehicle": (255, 128, 0),
               "sign": (0, 215, 255), "other": (200, 200, 200)}


class VisionSystem:
    def __init__(self, yolo_weights="yolov8n.pt", sign_weights=None,
                 focal_px=1000.0, use_seg=True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo = YOLO(yolo_weights)
        # Optional: custom model trained on GTSRB / traffic-sign dataset
        self.sign_yolo = YOLO(sign_weights) if sign_weights else None
        self.focal_px = focal_px
        self.use_seg = use_seg
        if use_seg:
            name = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
            self.proc = SegformerImageProcessor.from_pretrained(name)
            self.seg = SegformerForSemanticSegmentation.from_pretrained(name).to(self.device).eval()

    # ---------- 1. Lane detection (classical CV) ----------
    def detect_lanes(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)
        mask = np.zeros_like(edges)
        roi = np.array([[(int(.05 * w), h), (int(.45 * w), int(.6 * h)),
                         (int(.55 * w), int(.6 * h)), (int(.95 * w), h)]])
        cv2.fillPoly(mask, roi, 255)
        lines = cv2.HoughLinesP(cv2.bitwise_and(edges, mask), 1, np.pi / 180, 40,
                                minLineLength=40, maxLineGap=100)
        left, right = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 == x1:
                    continue
                s = (y2 - y1) / (x2 - x1)
                if abs(s) < 0.4:
                    continue
                (left if s < 0 else right).append((s, y1 - s * x1))
        out, ya, yb = [], h, int(.62 * h)
        for g in (left, right):
            if g:
                s, b = np.mean(g, axis=0)
                out.append((int((ya - b) / s), ya, int((yb - b) / s), yb))
        return out

    # ---------- 2. Road segmentation (SegFormer, Cityscapes) ----------
    @torch.no_grad()
    def segment_road(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
        logits = self.seg(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return (up.argmax(1)[0].cpu().numpy() == 0)  # class 0 = road

    # ---------- 3. Objects + distance ----------
    def detect_objects(self, frame, conf=0.4):
        dets = []
        models = [self.yolo] + ([self.sign_yolo] if self.sign_yolo else [])
        for m in models:
            r = m(frame, conf=conf, verbose=False)[0]
            for b in r.boxes:
                name = m.names[int(b.cls)]
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                group = next((g for g, s in GROUPS.items() if name in s), "other")
                if m is self.sign_yolo:
                    group = "sign"
                dist = None
                if name in REAL_HEIGHT_M and (y2 - y1) > 0:
                    dist = self.focal_px * REAL_HEIGHT_M[name] / (y2 - y1)
                dets.append(dict(name=name, group=group, conf=float(b.conf),
                                 box=(x1, y1, x2, y2), dist=dist))
        return dets

    # ---------- Full pipeline ----------
    def process(self, frame, lanes=True, objects=True, segment=True, conf=0.4):
        out = frame.copy()
        stats = {"pedestrian": 0, "vehicle": 0, "sign": 0, "nearest": None}
        if segment and self.use_seg:
            road = self.segment_road(frame)
            overlay = out.copy()
            overlay[road] = (0, 200, 0)
            out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
        if lanes:
            for x1, y1, x2, y2 in self.detect_lanes(frame):
                cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 6)
        if objects:
            for d in self.detect_objects(frame, conf):
                x1, y1, x2, y2 = d["box"]
                col = GROUP_COLOR[d["group"]]
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
                label = f'{d["name"]} {d["conf"]:.2f}'
                if d["dist"]:
                    label += f' | {d["dist"]:.1f}m'
                    if stats["nearest"] is None or d["dist"] < stats["nearest"]:
                        stats["nearest"] = d["dist"]
                cv2.putText(out, label, (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                if d["group"] in stats:
                    stats[d["group"]] += 1
        return out, stats