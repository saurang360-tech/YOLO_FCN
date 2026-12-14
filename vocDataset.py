"""CPU-only Pascal VOC 2012 dataset loader.

Keeps all three RGB channels (no grayscale conversion), returns images in
channels-first (3,H,W) format and bounding boxes in absolute pixel coordinates.
DetectionLoss assigns these boxes to grid cells during training.
"""
from pathlib import Path
import hashlib
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
    'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
)
CLASS_TO_ID = {name: idx for idx, name in enumerate(VOC_CLASSES)}


class VOCDataset:
    """Load VOC Detection train/val images and XML box annotations.

    Args:
        root: Path to VOC2012 (or parent VOCdevkit containing VOC2012).
        split: 'train', 'val', or 'trainval' from ImageSets/Main/<split>.txt.
        image_size: None to keep original resolution; or (height, width).
        normalize: If True return float32 RGB in [0,1]; otherwise uint8 [0,255].
        include_difficult: Keep VOC difficult objects; False filters them out.

    sample['image']: np.ndarray (3,H,W) RGB, never grayscale.
    sample['boxes']: np.ndarray (N,4) [xmin,ymin,xmax,ymax] in current image pixels.
    sample['labels']: np.ndarray (N,) class IDs in VOC_CLASSES order.
    sample['difficult'], sample['truncated']: boolean arrays (N,).
    sample['image_id'], sample['original_size'], sample['size']: metadata.
    """
    def __init__(self, root, split='train', image_size=None,
                 normalize=True, include_difficult=True, cache_dir=None):
        root = Path(root).expanduser()
        if (root / 'VOC2012').is_dir():
            root = root / 'VOC2012'
        self.root = root
        self.split = split
        self.normalize = normalize
        self.include_difficult = include_difficult

        if split not in ('train', 'val', 'trainval'):
            raise ValueError("split must be 'train', 'val', or 'trainval'")
        if image_size is not None:
            if (len(image_size) != 2 or
                    any(not isinstance(v, int) or v <= 0 for v in image_size)):
                raise ValueError('image_size must be (height, width), positive integers')
            image_size = tuple(image_size)
        self.image_size = image_size
        self.cache_dir = None
        if cache_dir is not None:
            key = f'{root.resolve()}|{image_size}|{include_difficult}'
            self.cache_dir = Path(cache_dir) / hashlib.sha256(key.encode()).hexdigest()[:16]
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        split_path = root / 'ImageSets' / 'Main' / f'{split}.txt'
        if not split_path.is_file():
            raise FileNotFoundError(f'VOC split file not found: {split_path}')
        self.image_ids = [line.split()[0] for line in split_path.read_text().splitlines()
                          if line.strip()]
        if not self.image_ids:
            raise ValueError(f'No images found in split: {split_path}')

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        cache_path = self.cache_dir / f'{image_id}.npz' if self.cache_dir else None
        if cache_path is not None and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                image = cached['image']
                if self.normalize:
                    image = image.astype(np.float32) / np.float32(255)
                return {
                    'image': image, 'boxes': cached['boxes'], 'labels': cached['labels'],
                    'difficult': cached['difficult'], 'truncated': cached['truncated'],
                    'image_id': image_id,
                    'original_size': tuple(int(x) for x in cached['original_size']),
                    'size': tuple(int(x) for x in cached['size']),
                }
        image_path = self.root / 'JPEGImages' / f'{image_id}.jpg'
        annotation_path = self.root / 'Annotations' / f'{image_id}.xml'

        with Image.open(image_path) as img:
            img = img.convert('RGB')  # preserve 3 colour channels, even for greyscale JPEGs
            original_w, original_h = img.size
            if self.image_size is not None:
                new_h, new_w = self.image_size
                img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            else:
                new_w, new_h = img.size
            rgb = np.asarray(img, dtype=np.uint8)
        image_uint8 = np.transpose(rgb, (2, 0, 1)).copy()
        image = image_uint8.astype(np.float32) / np.float32(255) if self.normalize else image_uint8

        root = ET.parse(annotation_path).getroot()
        boxes, labels, difficult, truncated = [], [], [], []
        for obj in root.findall('object'):
            class_name = obj.findtext('name', '').strip().lower()
            if class_name not in CLASS_TO_ID:
                raise ValueError(f'Unknown VOC class {class_name!r} in {annotation_path}')
            is_difficult = int(obj.findtext('difficult', '0')) != 0
            if is_difficult and not self.include_difficult:
                continue
            is_truncated = int(obj.findtext('truncated', '0')) != 0
            box = obj.find('bndbox')
            if box is None:
                raise ValueError(f'Missing bounding box for {image_id}')
            # XML corner coordinates. Treat them as pixel-coordinate boundaries;
            # don't round the scaled result, so annotations stay precise.
            xmin = float(box.findtext('xmin')) * new_w / original_w
            ymin = float(box.findtext('ymin')) * new_h / original_h
            xmax = float(box.findtext('xmax')) * new_w / original_w
            ymax = float(box.findtext('ymax')) * new_h / original_h
            xmin, xmax = min(max(xmin, 0), new_w), min(max(xmax, 0), new_w)
            ymin, ymax = min(max(ymin, 0), new_h), min(max(ymax, 0), new_h)
            if xmax <= xmin or ymax <= ymin:
                raise ValueError(f'Invalid box for {image_id}: {(xmin, ymin, xmax, ymax)}')
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_ID[class_name])
            difficult.append(is_difficult)
            truncated.append(is_truncated)

        sample = {
            'image': image,
            'boxes': np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            'labels': np.asarray(labels, dtype=np.int64),
            'difficult': np.asarray(difficult, dtype=np.bool_),
            'truncated': np.asarray(truncated, dtype=np.bool_),
            'image_id': image_id,
            'original_size': (original_h, original_w),
            'size': (new_h, new_w),
        }
        if cache_path is not None:
            # Workers can decode the same image concurrently. Unique temporary
            # names keep one writer from renaming another writer's open file.
            temporary = cache_path.with_name(cache_path.name + '.' + uuid.uuid4().hex + '.tmp')
            with temporary.open('wb') as handle:
                np.savez(handle, image=image_uint8, boxes=sample['boxes'], labels=sample['labels'],
                         difficult=sample['difficult'], truncated=sample['truncated'],
                         original_size=np.asarray(sample['original_size']), size=np.asarray(sample['size']))
            temporary.replace(cache_path)
        return sample

    def class_name(self, class_id):
        return VOC_CLASSES[int(class_id)]
