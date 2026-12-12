"""Compare VOC2012 ground-truth bounding boxes with a saved FCN checkpoint.

Run:
    python prediction_viewer.py  # opens a picker for saved .npz weights
    python prediction_viewer.py --checkpoint runs/voc_cpu/latest.npz
    python prediction_viewer.py --split val --threshold 0.35

CPU or CUDA inference. Model outputs are (5 + C, S, S) in CHW order.
The box convention matches detectionLoss.py:
  x/y = raw cell offsets; width/height = fractions of the image dimensions.
No additional learned prediction layers are used.

Shows RGB image, ground-truth boxes, predictions, and useful metadata entirely
inside a Matplotlib window. Keyboard: left/right arrows and R for random.
"""
from __future__ import annotations

import argparse
from collections import Counter
import random
from pathlib import Path
from tkinter import Tk, filedialog

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, Slider, TextBox
import numpy as np

from array_backend import to_numpy
from trainer import load_checkpoint, make_network, read_checkpoint, split_indices
from vocDataset import VOCDataset, VOC_CLASSES

COLORS = plt.get_cmap("tab20").colors


def choose_checkpoint() -> Path | None:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    checkpoint_dir = Path(__file__).resolve().parent / "runs" / "voc_cpu"
    try:
        filename = filedialog.askopenfilename(
            parent=root, title="Choose trained YOLO_FCN weights (.npz)",
            initialdir=str(checkpoint_dir if checkpoint_dir.is_dir() else Path(__file__).resolve().parent),
            filetypes=[("NumPy checkpoints", "*.npz"), ("All files", "*.*")])
    finally:
        root.destroy()
    return Path(filename) if filename else None


def choose_dataset() -> Path | None:
    root = Tk()
    root.withdraw()
    try:
        name = filedialog.askdirectory(parent=root, title="Choose VOCdevkit or VOC2012 directory")
    finally:
        root.destroy()
    return Path(name) if name else None


def locate_dataset(path: Path | None) -> Path | None:
    if path is not None:
        return path.expanduser()
    base = Path(__file__).resolve().parent
    for candidate in (base / "VOCdevkit", base / "VOC2012",
                      base.parent / "VOCdevkit", Path.cwd() / "VOCdevkit",
                      Path.cwd() / "VOC2012"):
        if (candidate / "VOC2012" / "ImageSets" / "Main" / "train.txt").is_file() or (
                candidate / "ImageSets" / "Main" / "train.txt").is_file():
            return candidate
    return choose_dataset()


def rgb_hwc(sample):
    img = np.asarray(sample["image"])
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"Expected image (3,H,W), received {img.shape}")
    img = np.moveaxis(img, 0, -1)
    if img.dtype.kind == "f":
        return np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0., -z))


def decode_predictions(raw, image_size, *, threshold=0.25, max_candidates=100):
    """Decode one-box-per-cell predictions in the exact DetectionLoss convention.

    Returns list of dicts with class_id, objectness, class_probability,
    confidence, box=(xmin,ymin,xmax,ymax), row, col.
    Coordinates are clipped to visible image; invalid/zero-area boxes are skipped.
    Uses raw linear box predictions and does NOT apply sigmoid to box offsets.
    """
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[0] < 6 or raw.shape[1] != raw.shape[2]:
        raise ValueError("Expected (5 + C, S, S) prediction tensor")
    if not np.isfinite(raw).all():
        raise ValueError("Predictions contain NaN or infinity")
    h, w = image_size
    if h <= 0 or w <= 0 or not 0 <= threshold <= 1 or max_candidates <= 0:
        raise ValueError("Invalid size, threshold, or candidate limit")
    s = raw.shape[1]
    objectness = sigmoid(raw[0])
    logits = raw[5:].astype(np.float64)
    logits -= logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    probabilities = e / e.sum(axis=0, keepdims=True)
    classes = probabilities.argmax(axis=0)
    class_probs = probabilities.max(axis=0)
    confidence = objectness * class_probs

    flat_confidence = confidence.ravel()
    candidates = np.flatnonzero(flat_confidence >= threshold)
    # Stable sorting preserves row-major order for equal confidence scores.
    best = candidates[np.argsort(-flat_confidence[candidates], kind="stable")]
    detections = []
    for flat in best[:max_candidates]:
        row, col = divmod(int(flat), s)
        offset_x, offset_y, bw, bh = map(float, raw[1:5, row, col])
        cx = (col + offset_x) * w / s
        cy = (row + offset_y) * h / s
        width = bw * w
        height = bh * h
        x0 = float(np.clip(cx-width/2, 0, w))
        y0 = float(np.clip(cy-height/2, 0, h))
        x1 = float(np.clip(cx+width/2, 0, w))
        y1 = float(np.clip(cy+height/2, 0, h))
        if x1 <= x0 or y1 <= y0:
            continue
        detections.append({
            "class_id": int(classes[row, col]),
            "objectness": float(objectness[row, col]),
            "class_probability": float(class_probs[row, col]),
            "confidence": float(confidence[row, col]),
            "box": (x0, y0, x1, y1),
            "row": row,
            "col": col,
        })
    return detections


def box_iou(a, b):
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0, x1-x0)*max(0, y1-y0)
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.


def nms(detections, iou_threshold=0.5, max_detections=30):
    """Class-aware greedy non-maximum suppression."""
    if not 0 <= iou_threshold <= 1 or max_detections <= 0:
        raise ValueError("Invalid NMS arguments")
    keep = []
    for det in sorted(detections, key=lambda d: -d["confidence"]):
        if any(det["class_id"] == other["class_id"] and
               box_iou(det["box"], other["box"]) > iou_threshold
               for other in keep):
            continue
        keep.append(det)
        if len(keep) >= max_detections:
            break
    return keep


class PredictionBrowser:
    def __init__(self, model, dataset, *, threshold=0.25, iou_threshold=0.5,
                 max_detections=30, shuffle=False, epoch=None):
        self.model = model
        self.dataset = dataset
        self.position = 0
        self.order = list(range(len(dataset)))
        if shuffle:
            random.shuffle(self.order)
        self.epoch = epoch
        self.max_detections = max_detections
        self.show_labels = True
        self.use_nms = True
        self.show_boxes = True
        self._candidate_threshold = None
        self._candidates = []
        self._selected = []
        self._highlight = None

        self.fig = plt.figure(figsize=(11, 6.4))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("YOLO prediction viewer")
        grid = self.fig.add_gridspec(
            1, 3, left=.035, right=.97, bottom=.23, top=.86,
            width_ratios=[2, 2, 1.2], wspace=.12)
        self.truth_ax = self.fig.add_subplot(grid[0, 0])
        self.pred_ax = self.fig.add_subplot(grid[0, 1], sharex=self.truth_ax, sharey=self.truth_ax)
        self.details_ax = self.fig.add_subplot(grid[0, 2])
        self.details_ax.set_axis_off()
        self.truth_image = self.truth_ax.imshow(np.zeros((2, 2, 3), dtype=np.uint8))
        self.pred_image = self.pred_ax.imshow(np.zeros((2, 2, 3), dtype=np.uint8))
        self.header = self.fig.suptitle("", fontsize=14)
        self.details = self.details_ax.text(
            .02, .98, "", transform=self.details_ax.transAxes,
            va="top", ha="left", fontsize=10, linespacing=1.25)
        self.status = self.fig.text(.04, .195, "", fontsize=9, color="dimgray")

        prev = Button(self.fig.add_axes([.04, .03, .09, .048]), "Previous")
        next_btn = Button(self.fig.add_axes([.14, .03, .09, .048]), "Next")
        random_btn = Button(self.fig.add_axes([.24, .03, .09, .048]), "Random")
        self.prev_button, self.next_button, self.random_button = prev, next_btn, random_btn
        prev.on_clicked(lambda _: self.move(-1))
        next_btn.on_clicked(lambda _: self.move(1))
        random_btn.on_clicked(lambda _: self.random_image())
        self.index_box = TextBox(self.fig.add_axes([.405, .03, .08, .048]),
                                 "Index ", initial="1")
        self.index_box.on_submit(self.jump)
        self.threshold_slider = Slider(
            self.fig.add_axes([.14, .127, .32, .025]),
            "Confidence", valmin=0, valmax=1, valinit=threshold, valstep=.01, valfmt="%.2f")
        self.threshold_slider.on_changed(lambda _: self.redraw_predictions())
        self.iou_slider = Slider(
            self.fig.add_axes([.60, .127, .17, .025]),
            "NMS overlap", valmin=0, valmax=1, valinit=iou_threshold, valfmt="%.2f")
        self.iou_slider.on_changed(lambda _: self.redraw_predictions())
        self.check = CheckButtons(
            self.fig.add_axes([.85, .034, .12, .125]),
            ["NMS", "Boxes", "Labels"], [True, True, True])
        self.check.on_clicked(self.toggle)
        self.reset_button = Button(self.fig.add_axes([.59, .03, .18, .048]), "Reset filters")
        self.reset_button.on_clicked(self.reset_filters)
        self.fig.canvas.mpl_connect("key_press_event", self.keypress)
        self.fig.canvas.mpl_connect("button_press_event", self.inspect_prediction)
        self.load_sample()

    def move(self, step):
        self.position = (self.position + step) % len(self.order)
        self.load_sample()

    def random_image(self):
        if len(self.order) > 1:
            next_position = random.randrange(len(self.order)-1)
            self.position = next_position + (next_position >= self.position)
        self.load_sample()

    def jump(self, raw):
        try:
            n = int(raw)
            if not 1 <= n <= len(self.order):
                raise ValueError
        except ValueError:
            self.status.set_text(f"Enter an index from 1 to {len(self.order)}")
            self.fig.canvas.draw_idle()
            return
        self.position = n-1
        self.load_sample()

    def keypress(self, event):
        if self.index_box.capturekeystrokes:
            return
        if event.key == "left":
            self.move(-1)
        elif event.key == "right":
            self.move(1)
        elif event.key == "r":
            self.random_image()

    def toggle(self, label):
        if label == "NMS":
            self.use_nms = not self.use_nms
        elif label == "Labels":
            self.show_labels = not self.show_labels
        elif label == "Boxes":
            self.show_boxes = not self.show_boxes
        self.redraw_predictions()

    def reset_filters(self, event):
        self.threshold_slider.reset()
        self.iou_slider.reset()
        for index, checked in enumerate(self.check.get_status()):
            if not checked:
                self.check.set_active(index)

    @staticmethod
    def draw_boxes(ax, entries, *, predicted, labels=True):
        for entry in reversed(entries):
            class_id = int(entry["class_id"])
            color = COLORS[class_id % len(COLORS)]
            x0, y0, x1, y1 = entry["box"]
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0, fill=False,
                                   linewidth=1.8, edgecolor=color))
            if labels:
                class_name = VOC_CLASSES[class_id] if class_id < len(VOC_CLASSES) else str(class_id)
                caption = class_name
                if predicted:
                    caption += f' {entry["confidence"]:.0%}'
                ax.text(x0, y0, caption, fontsize=8, color="white", va="top", clip_on=True,
                        bbox=dict(facecolor="#20242b", alpha=.85, pad=2, edgecolor="none"))

    def load_sample(self):
        self._sample = self.dataset[self.order[self.position]]
        image = self._sample["image"]
        if image.shape != self.model.input_shape:
            raise ValueError(f"Dataset image {image.shape} does not match network {self.model.input_shape}")
        self._raw = to_numpy(self.model.forward(image, cache=False))
        self._candidate_threshold = None
        rgb = rgb_hwc(self._sample)
        h, w = rgb.shape[:2]
        for ax, artist, title in [
            (self.truth_ax, self.truth_image, "Ground truth · VOC annotation"),
            (self.pred_ax, self.pred_image, "Model predictions"),
        ]:
            artist.set_data(rgb)
            artist.set_extent((0, w, h, 0))
            ax.set_xlim(0,w)
            ax.set_ylim(h,0)
            ax.set_title(title, fontsize=12)
            ax.axis("off")
        self._truth = [{"class_id": int(cls), "box": tuple(map(float, box))}
                       for box, cls in zip(self._sample["boxes"], self._sample["labels"])]
        self.header.set_text(
            f'{self.position+1}/{len(self.order)} · {self._sample["image_id"]} '
            f'· {self.dataset.split} · checkpoint epoch {self.epoch}')
        # Updating the displayed index must not submit another jump.
        self.index_box.eventson = False
        try:
            self.index_box.set_val(str(self.position + 1))
        finally:
            self.index_box.eventson = True
        self.redraw_predictions()

    def redraw_predictions(self):
        threshold = float(self.threshold_slider.val)
        if self._candidate_threshold != threshold:
            self._candidates = decode_predictions(
                self._raw, self._sample["image"].shape[1:],
                threshold=threshold, max_candidates=max(100, self.max_detections),
            )
            self._candidate_threshold = threshold
        self._selected = (
            nms(self._candidates, self.iou_slider.val, self.max_detections)
            if self.use_nms else self._candidates[:self.max_detections]
        )
        self._highlight = None
        for ax, entries, predicted in (
            (self.truth_ax, self._truth, False),
            (self.pred_ax, self._selected, True),
        ):
            for artist in [*ax.patches, *ax.texts]:
                artist.remove()
            if self.show_boxes:
                self.draw_boxes(ax, entries, predicted=predicted, labels=self.show_labels)
        self.show_details()
        self.status.set_text(
            "Left / Right to browse   |   R for random   |   Click a prediction to inspect it"
        )
        self.fig.canvas.draw_idle()

    def show_details(self, detection=None):
        counts = Counter(VOC_CLASSES[item["class_id"]] for item in self._truth)
        truth = [f"{name}: {count}" for name, count in counts.most_common(5)]
        lines = [
            f"Ground truth ({len(self._truth)})", *(truth or ["No annotations"]),
            "", f"Predictions ({len(self._selected)})",
        ]
        if detection is None:
            lines.extend(
                f"{self.class_name(item)}  {item['confidence']:.1%}"
                for item in self._selected[:5]
            )
            if self._selected:
                lines.extend(["", "Click a box for its scores."])
            else:
                lines.append("None above the confidence cutoff")
        else:
            lines.extend([
                self.class_name(detection),
                f"Confidence  {detection['confidence']:.1%}",
                f"Objectness  {detection['objectness']:.1%}",
                f"Class probability  {detection['class_probability']:.1%}",
                f"Grid cell  {detection['row'] + 1}, {detection['col'] + 1}",
            ])
        self.details.set_text("\n".join(lines))

    @staticmethod
    def class_name(detection):
        class_id = detection["class_id"]
        return VOC_CLASSES[class_id] if class_id < len(VOC_CLASSES) else str(class_id)

    def inspect_prediction(self, event):
        if event.button != 1 or event.inaxes is not self.pred_ax or not self.show_boxes:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return
        if self._highlight is not None:
            self._highlight.remove()
            self._highlight = None
        for detection in self._selected:
            x0, y0, x1, y1 = detection["box"]
            if x0 <= event.xdata <= x1 and y0 <= event.ydata <= y1:
                self._highlight = self.pred_ax.add_patch(Rectangle(
                    (x0, y0), x1 - x0, y1 - y0, fill=False,
                    edgecolor="white", linewidth=2, linestyle="--",
                ))
                self.show_details(detection)
                break
        else:
            self.show_details()
        self.fig.canvas.draw_idle()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Optional checkpoint path; omit to choose weights in a file picker")
    parser.add_argument("--dataset",type=Path,default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for model inference")
    parser.add_argument("--split",choices=("train","val","trainval","run-train","run-val"),
                        default=None, help="Default: run-val for a 60/40 checkpoint, otherwise official VOC val")
    parser.add_argument("--threshold",type=float,default=.25)
    parser.add_argument("--iou",type=float,default=.5)
    parser.add_argument("--max-detections",type=int,default=30)
    parser.add_argument("--shuffle",action="store_true")
    args=parser.parse_args(argv)
    if args.checkpoint is None:
        args.checkpoint = choose_checkpoint()
        if args.checkpoint is None:
            return  # User cancelled file selection
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    meta=read_checkpoint(args.checkpoint)
    options = meta.get("training_options") or {}
    if args.split is None:
        args.split = "run-val" if "train_fraction" in options else "val"
    if args.split.startswith("run-") and "train_fraction" not in options:
        parser.error("This checkpoint has no saved 60/40 split")
    try:
        model = make_network(meta["config"], int(meta["seed"]), device=args.device)
    except ValueError as exc:
        parser.error(str(exc))
    load_checkpoint(args.checkpoint,model)
    dataset_root=locate_dataset(args.dataset)
    if dataset_root is None:
        return
    _,h,w=meta["config"]["input_shape"]
    source_split = "trainval" if args.split.startswith("run-") else args.split
    dataset=VOCDataset(dataset_root,split=source_split,image_size=(h,w),
                       normalize=True,include_difficult=True)
    if args.split.startswith("run-"):
        train_indices, val_indices = split_indices(len(dataset), options["train_fraction"], int(meta["seed"]))
        indices = train_indices if args.split == "run-train" else val_indices
        dataset.image_ids = [dataset.image_ids[int(i)] for i in indices]
        dataset.split = args.split
    browser=PredictionBrowser(model,dataset,threshold=args.threshold,
                              iou_threshold=args.iou,max_detections=args.max_detections,
                              shuffle=args.shuffle,epoch=meta["epoch"])
    plt.show()
    return browser


if __name__=="__main__":
    main()
