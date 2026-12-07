"""Run: python dataset_example.py /path/to/VOCdevkit [train|val|trainval]"""
import sys
from vocDataset import VOCDataset, VOC_CLASSES

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python dataset_example.py /path/to/VOCdevkit [train|val|trainval]')
    ds = VOCDataset(root=sys.argv[1], split=sys.argv[2] if len(sys.argv) > 2 else 'train',
                    image_size=(128, 128), normalize=True)
    sample = ds[0]
    print('Total images:', len(ds))
    print('Image ID:', sample['image_id'])
    print('RGB tensor:', sample['image'].shape, sample['image'].dtype)
    print('Pixel range:', float(sample['image'].min()), float(sample['image'].max()))
    print('Boxes (xmin, ymin, xmax, ymax):\n', sample['boxes'])
    print('Classes:', [VOC_CLASSES[idx] for idx in sample['labels']])
    print('Difficult:', sample['difficult'])
