"""Build a lean VOC2007+VOC2012 trainval dataset from the official 2007 tar.

Only detection JPEGs, XML annotations, and the three main split lists are kept.
VOC2012 files are hard-linked when possible, so they consume no extra image space.
"""
import argparse
import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import tarfile
import xml.etree.ElementTree as ET

from PIL import Image


PREFIX = "VOCdevkit/VOC2007/"
SPLITS = ("train", "val", "trainval")


def read_ids(text):
    ids = [line.split()[0] for line in text.splitlines() if line.strip()]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_]+", image_id) for image_id in ids):
        raise ValueError("Invalid or duplicate image ID in a split")
    return ids


def link_or_symlink(source, dest):
    try:
        os.link(source, dest)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        dest.symlink_to(os.path.relpath(source.resolve(), dest.parent))


def copy_tar_member(archive, name, dest):
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f"Not a regular archive file: {name}")
    with archive.extractfile(member) as source, dest.open("wb") as target:
        shutil.copyfileobj(source, target)


def build(archive_path, voc2012, output):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    temporary = output.with_name(output.name + ".building")
    if temporary.exists():
        raise FileExistsError(f"Incomplete previous build exists: {temporary}")
    source_splits = {
        split: read_ids((voc2012 / "ImageSets" / "Main" / f"{split}.txt").read_text())
        for split in SPLITS
    }
    with tarfile.open(archive_path, "r:") as archive:
        archive_splits = {
            split: read_ids(archive.extractfile(PREFIX + f"ImageSets/Main/{split}.txt").read().decode())
            for split in SPLITS
        }
        if len(source_splits["trainval"]) != 11540 or len(archive_splits["trainval"]) != 5011:
            raise ValueError("Unexpected official VOC trainval counts")
        if set(source_splits["trainval"]) & set(archive_splits["trainval"]):
            raise ValueError("VOC2007 and VOC2012 image IDs overlap")
        if any(set(source_splits[part]) & set(source_splits[other]) for part, other in (("train", "val"),)):
            raise ValueError("VOC2012 training and validation lists overlap")
        for directory in ("JPEGImages", "Annotations", "ImageSets/Main"):
            (temporary / directory).mkdir(parents=True, exist_ok=True)

        for image_id in source_splits["trainval"]:
            for directory, extension in (("JPEGImages", ".jpg"), ("Annotations", ".xml")):
                source = voc2012 / directory / f"{image_id}{extension}"
                if not source.is_file():
                    raise FileNotFoundError(source)
                link_or_symlink(source, temporary / directory / source.name)
        for image_id in archive_splits["trainval"]:
            for directory, extension in (("JPEGImages", ".jpg"), ("Annotations", ".xml")):
                filename = f"{image_id}{extension}"
                copy_tar_member(archive, PREFIX + directory + "/" + filename,
                                temporary / directory / filename)

    # Exact duplicate photos can otherwise land on opposite sides of the
    # trainer's random split. Keep the first ID and its annotation.
    seen_hashes = {}
    duplicates = set()
    for image_id in source_splits["trainval"] + archive_splits["trainval"]:
        digest = hashlib.sha256((temporary / "JPEGImages" / f"{image_id}.jpg").read_bytes()).digest()
        if digest in seen_hashes:
            duplicates.add(image_id)
        else:
            seen_hashes[digest] = image_id
    for image_id in duplicates:
        (temporary / "JPEGImages" / f"{image_id}.jpg").unlink()
        (temporary / "Annotations" / f"{image_id}.xml").unlink()
    for split in SPLITS:
        ids = [image_id for image_id in source_splits[split] + archive_splits[split]
               if image_id not in duplicates]
        (temporary / "ImageSets" / "Main" / f"{split}.txt").write_text("\n".join(ids) + "\n")
    expected = len(source_splits["trainval"]) + len(archive_splits["trainval"]) - len(duplicates)
    for directory, extension in (("JPEGImages", ".jpg"), ("Annotations", ".xml")):
        files = list((temporary / directory).glob("*" + extension))
        if len(files) != expected:
            raise ValueError(f"Expected {expected} {directory} files; found {len(files)}")
    for image_id in archive_splits["trainval"]:
        if image_id in duplicates:
            continue
        with Image.open(temporary / "JPEGImages" / f"{image_id}.jpg") as image:
            image.verify()
        if not ET.parse(temporary / "Annotations" / f"{image_id}.xml").getroot().findall("object"):
            raise ValueError(f"No detection objects for {image_id}")
    temporary.rename(output)
    print(f"Built {output}: {expected} labeled images "
          f"({len(source_splits['trainval'])} VOC2012 + {len(archive_splits['trainval'])} VOC2007 "
          f"minus {len(duplicates)} exact duplicates)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Official VOC2007 trainval tar")
    parser.add_argument("--voc2012", type=Path, default=Path("VOCdevkit/VOC2012"))
    parser.add_argument("--output", type=Path, default=Path("VOCdevkit/VOC0712"))
    args = parser.parse_args()
    build(args.archive, args.voc2012, args.output)


if __name__ == "__main__":
    main()
