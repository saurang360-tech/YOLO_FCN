"""Browse PASCAL VOC2012 RGB images, bounding boxes, and XML annotations.

Launch with: python dataset_example.py
Optional: python dataset_example.py --dataset VOCdevkit --split val

Uses Matplotlib like the original Natural Images browser; no trained model or
checkpoint is required. RGB channels are preserved. All information is in GUI.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, TextBox
import numpy as np

from vocDataset import VOCDataset, VOC_CLASSES

COLORS = plt.get_cmap('tab20').colors


def locate_dataset(given: Path | None) -> Path | None:
    """Try local VOC roots, otherwise open a native folder chooser."""
    if given is not None:
        return given.expanduser()
    here = Path(__file__).resolve().parent
    for root in (here / 'VOCdevkit', here / 'VOC2012', here.parent / 'VOCdevkit',
                 Path.cwd() / 'VOCdevkit', Path.cwd() / 'VOC2012'):
        if (root / 'VOC2012' / 'ImageSets' / 'Main' / 'train.txt').exists() or \
           (root / 'ImageSets' / 'Main' / 'train.txt').exists():
            return root
    dialog = tk.Tk()
    dialog.withdraw()
    try:
        chosen = filedialog.askdirectory(parent=dialog, title='Select VOCdevkit or VOC2012 directory')
    finally:
        dialog.destroy()
    return Path(chosen) if chosen else None


def rgb_hwc(sample: dict) -> np.ndarray:
    """Convert loader CHW RGB to display-ready HWC RGB without grayscale."""
    image = np.asarray(sample['image'])
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f'Expected RGB CHW image (3,H,W), got {image.shape}')
    result = np.moveaxis(image, 0, -1)
    if np.issubdtype(result.dtype, np.floating):
        result = np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)
    else:
        result = np.clip(result, 0, 255).astype(np.uint8)
    return result


class VOCDatasetBrowser:
    """Matplotlib image explorer for VOC ground-truth boxes, not predictions."""

    def __init__(self, dataset: VOCDataset, *, shuffle: bool = False):
        self.dataset = dataset
        self.order = list(range(len(dataset)))
        if shuffle:
            random.shuffle(self.order)
        self.position = 0
        self.show_boxes = True
        self.show_labels = True
        self.fig = plt.figure(figsize=(14, 8.4))
        self.fig.suptitle('PASCAL VOC2012 — RGB annotation browser', fontsize=15)
        self.fig.subplots_adjust(left=.04, right=.97, top=.88, bottom=.15)
        grid = self.fig.add_gridspec(2, 3, width_ratios=[2.7, 1, 1.3],
                                    height_ratios=[3, 1.35], wspace=.22, hspace=.25)
        self.image_ax = self.fig.add_subplot(grid[:, 0])
        self.image_ax.set_title('Image + ground-truth bounding boxes')
        self.image_ax.axis('off')
        self.image_artist = self.image_ax.imshow(np.zeros((2, 2, 3), dtype=np.uint8))
        self.input_ax = self.fig.add_subplot(grid[0, 1])
        self.input_ax.set_title('RGB model input')
        self.input_ax.axis('off')
        self.input_artist = self.input_ax.imshow(np.zeros((2, 2, 3), dtype=np.uint8))
        self.meta_ax = self.fig.add_subplot(grid[1, 1])
        self.meta_ax.axis('off')
        self.meta_artist = self.meta_ax.text(0, 1, '', va='top', fontsize=10,
                                            family='monospace', transform=self.meta_ax.transAxes)
        self.table_ax = self.fig.add_subplot(grid[:, 2])
        self.table_ax.axis('off')
        self.table_ax.set_title('VOC XML annotations', fontsize=11, pad=12)
        self.annotation_artists = []
        self.heading = self.fig.text(.045, .935, '', fontsize=11)
        self.status = self.fig.text(.045, .115, '', fontsize=9, color='dimgray')

        self.btn_prev = Button(self.fig.add_axes([.13, .035, .11, .055]), 'Previous')
        self.btn_next = Button(self.fig.add_axes([.25, .035, .11, .055]), 'Next')
        self.btn_random = Button(self.fig.add_axes([.37, .035, .11, .055]), 'Random')
        self.btn_prev.on_clicked(lambda _: self.move(-1))
        self.btn_next.on_clicked(lambda _: self.move(1))
        self.btn_random.on_clicked(lambda _: self.pick_random())

        self.index_box = TextBox(self.fig.add_axes([.54, .038, .09, .045]), 'Index ', initial='1')
        self.index_box.on_submit(self.jump)
        self.check = CheckButtons(self.fig.add_axes([.70, .025, .15, .085]),
                                  ['Boxes', 'Labels'], [True, True])
        self.check.on_clicked(self.toggle)
        self.fig.canvas.mpl_connect('key_press_event', self.keypress)
        self.fig.canvas.mpl_connect('resize_event', lambda _: self.fig.canvas.draw_idle())
        self.draw()

    def toggle(self, label: str) -> None:
        if label == 'Boxes':
            self.show_boxes = not self.show_boxes
        elif label == 'Labels':
            self.show_labels = not self.show_labels
        self.draw()

    def keypress(self, event) -> None:
        if self.index_box.capturekeystrokes:
            return
        if event.key == 'left':
            self.move(-1)
        elif event.key == 'right':
            self.move(1)
        elif event.key == 'r':
            self.pick_random()

    def move(self, step: int) -> None:
        self.position = (self.position + step) % len(self.order)
        self.draw()

    def pick_random(self) -> None:
        if len(self.order) > 1:
            nxt = random.randrange(len(self.order) - 1)
            self.position = nxt + (nxt >= self.position)
        self.draw()

    def jump(self, raw: str) -> None:
        try:
            number = int(raw)
            if not 1 <= number <= len(self.order):
                raise ValueError()
        except ValueError:
            self.status.set_text(f'Enter an image index between 1 and {len(self.order)}')
            self.fig.canvas.draw_idle()
            return
        self.position = number - 1
        self.draw()

    def draw(self) -> None:
        sample = self.dataset[self.order[self.position]]
        rgb = rgb_hwc(sample)
        h, w = rgb.shape[:2]
        self.image_artist.set_data(rgb)
        self.image_artist.set_extent((0, w, h, 0))
        self.image_ax.set_xlim(0, w)
        self.image_ax.set_ylim(h, 0)
        for patch in list(self.image_ax.patches):
            patch.remove()
        for text in list(self.image_ax.texts):
            text.remove()
        names = []
        boxes = np.asarray(sample['boxes'])
        labels = np.asarray(sample['labels'])
        for i, (box, class_id) in enumerate(zip(boxes, labels)):
            name = VOC_CLASSES[int(class_id)]
            names.append(name)
            x1, y1, x2, y2 = map(float, box)
            colour = COLORS[int(class_id) % len(COLORS)]
            if self.show_boxes:
                self.image_ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                                  fill=False, linewidth=2, edgecolor=colour))
            if self.show_labels:
                self.image_ax.text(x1, max(0, y1-3), f'{i+1}: {name}', color='white',
                                   fontsize=8, va='bottom', ha='left',
                                   bbox={'facecolor': colour, 'alpha': .88, 'pad': 2,
                                         'edgecolor': 'none'})
        self.input_artist.set_data(rgb)
        self.input_artist.set_extent((0, w, h, 0))
        self.input_ax.set_xlim(0, w)
        self.input_ax.set_ylim(h, 0)
        self.input_ax.set_title(f'RGB tensor 3 × {h} × {w}', fontsize=10)
        original_h, original_w = sample['original_size']
        self.heading.set_text(f'{self.position+1} / {len(self.order)}  ·  {sample["image_id"]}  ·  '
                              f'{self.dataset.split}  ·  {len(boxes)} object(s)')
        self.meta_artist.set_text(
            f'Original: {original_w} × {original_h}\n'
            f'Loaded:   {w} × {h}\n'
            f'Channels: RGB (3)\n'
            f'Dtype:    {sample["image"].dtype}\n'
            f'Range:    {float(np.min(sample["image"])):.3g} – '
            f'{float(np.max(sample["image"])):.3g}\n'
            f'Objects:  {len(boxes)}')
        # Render compact, independent annotation cards instead of a stretched
        # Matplotlib table. Long headings and fixed-height table rows previously
        # overlapped and made two-object images nearly unreadable.
        for artist in self.annotation_artists:
            artist.remove()
        self.annotation_artists.clear()
        visible_limit = 10
        for i, (box, name) in enumerate(zip(boxes[:visible_limit], names[:visible_limit])):
            x1, y1, x2, y2 = map(float, box)
            difficult = bool(sample['difficult'][i])
            truncated = bool(sample['truncated'][i])
            y_top = .965 - i * .092
            colour = COLORS[int(labels[i]) % len(COLORS)]
            self.annotation_artists.append(self.table_ax.text(
                .035, y_top, f'{i+1}. {name}', transform=self.table_ax.transAxes,
                va='top', ha='left', fontsize=10, fontweight='bold', color=colour,
            ))
            self.annotation_artists.append(self.table_ax.text(
                .06, y_top - .030,
                f'({x1:.0f}, {y1:.0f}) → ({x2:.0f}, {y2:.0f})',
                transform=self.table_ax.transAxes, va='top', ha='left',
                fontsize=9, family='monospace',
            ))
            self.annotation_artists.append(self.table_ax.text(
                .06, y_top - .057,
                f'Difficult: {"Yes" if difficult else "No"}   '
                f'Truncated: {"Yes" if truncated else "No"}',
                transform=self.table_ax.transAxes, va='top', ha='left',
                fontsize=8, color='dimgray',
            ))
        if not len(boxes):
            self.annotation_artists.append(self.table_ax.text(
                .04, .96, 'No annotated objects', transform=self.table_ax.transAxes,
                va='top', fontsize=10))
        hidden_count = max(0, len(boxes) - visible_limit)
        self.status.set_text('← / → browse  ·  R random  ·  Index is 1-based'
                             + (f'  ·  {hidden_count} more objects hidden' if hidden_count else ''))
        # Updating the displayed index must not reload the image via jump().
        self.index_box.eventson = False
        try:
            self.index_box.set_val(str(self.position + 1))
        finally:
            self.index_box.eventson = True
        self.fig.canvas.draw_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=None,
                        help='VOCdevkit or VOC2012 directory (auto-detected if omitted)')
    parser.add_argument('--split', choices=('train', 'val', 'trainval'), default='train')
    parser.add_argument('--size', type=int, default=None,
                        help='Optional square image resizing, e.g. --size 128')
    parser.add_argument('--shuffle', action='store_true', help='Shuffle browsing order')
    args = parser.parse_args()
    root = locate_dataset(args.dataset)
    if root is None:
        return
    try:
        dataset = VOCDataset(root=root, split=args.split,
                             image_size=(args.size, args.size) if args.size else None,
                             normalize=False, include_difficult=True)
        if not len(dataset):
            raise ValueError('Selected dataset split contains no images')
        viewer = VOCDatasetBrowser(dataset, shuffle=args.shuffle)
        plt.show()
    except (OSError, ValueError, KeyError) as exc:
        # GUI errors rather than stdout/stderr for normal app operation.
        from tkinter import messagebox
        dialog = tk.Tk()
        dialog.withdraw()
        try:
            messagebox.showerror('PASCAL VOC viewer error', str(exc), parent=dialog)
        finally:
            dialog.destroy()


if __name__ == '__main__':
    main()
