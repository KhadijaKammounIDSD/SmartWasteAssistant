"""Download TACO and convert its COCO boxes to YOLO supercategory labels."""

import argparse
import csv
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from PIL import Image, ImageOps


ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
)
USER_AGENT = "SmartWasteSortingAssistant/1.0 (TACO dataset preparation)"


def _download(url: str, destination: Path, retries: int = 3) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                content = response.read()
            temporary_path = destination.with_name(destination.name + ".part")
            temporary_path.write_bytes(content)
            temporary_path.replace(destination)
            return
        except (OSError, urllib.error.URLError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(attempt + 1)
    raise RuntimeError(f"Unable to download {url}: {last_error}") from last_error


def _safe_image_path(root: Path, file_name: str) -> Path:
    relative_path = Path(*PurePosixPath(file_name).parts)
    destination = (root / "images" / relative_path).resolve()
    if not destination.is_relative_to((root / "images").resolve()):
        raise ValueError(f"Unsafe image path in TACO annotations: {file_name}")
    return destination


def _load_annotations(dataset_root: Path) -> dict[str, Any]:
    annotation_path = dataset_root / "annotations.json"
    if not annotation_path.is_file():
        print(f"Downloading official TACO annotations to {annotation_path}")
        _download(ANNOTATIONS_URL, annotation_path)
    with annotation_path.open(encoding="utf-8") as file:
        annotations = json.load(file)
    for key in ("images", "annotations", "categories"):
        if not isinstance(annotations.get(key), list):
            raise ValueError(f"TACO annotations are missing a valid {key!r} list")
    return annotations


def _download_images(
    dataset_root: Path, images: list[dict[str, Any]]
) -> tuple[dict[int, Path], list[tuple[str, str]]]:
    available: dict[int, Path] = {}
    failures: list[tuple[str, str]] = []
    for index, image_info in enumerate(images, start=1):
        file_name = image_info.get("file_name")
        if not isinstance(file_name, str):
            failures.append((str(image_info.get("id")), "missing file_name"))
            continue
        image_path = _safe_image_path(dataset_root, file_name)
        if not image_path.is_file():
            image_url = image_info.get("flickr_url") or image_info.get("coco_url")
            if not image_url:
                failures.append((file_name, "missing source URL"))
                continue
            try:
                _download(image_url, image_path)
            except RuntimeError as error:
                fallback_url = image_info.get("flickr_640_url")
                if not fallback_url or fallback_url == image_url:
                    failures.append((file_name, str(error)))
                    continue
                try:
                    _download(fallback_url, image_path)
                except RuntimeError as fallback_error:
                    failures.append((file_name, str(fallback_error)))
                    continue

        try:
            with Image.open(image_path) as image:
                image.verify()
        except (OSError, ValueError) as error:
            failures.append((file_name, f"invalid image file: {error}"))
            image_path.unlink(missing_ok=True)
            continue
        available[int(image_info["id"])] = image_path
        if index % 100 == 0 or index == len(images):
            print(f"Downloaded/checked {index}/{len(images)} TACO images")
    return available, failures


def _split_ids(image_ids: list[int], seed: int) -> dict[str, list[int]]:
    if len(image_ids) < 3:
        raise ValueError("At least 3 images are needed for train, val, and test splits")
    shuffled = sorted(image_ids)
    random.Random(seed).shuffle(shuffled)
    train_end = max(1, min(int(len(shuffled) * 0.70), len(shuffled) - 2))
    val_end = max(
        train_end + 1,
        min(train_end + int(len(shuffled) * 0.15), len(shuffled) - 1),
    )
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def _convert_bbox(
    bbox: list[float],
    frame_width: float,
    frame_height: float,
) -> tuple[float, float, float, float] | None:
    """COCO ``[x, y, w, h]`` pixels -> normalized YOLO ``cx cy w h``.

    TACO boxes are expressed in the annotation frame given by the image entry's
    ``width``/``height`` (the EXIF-oriented, displayed image). Normalizing by that
    frame makes the label independent of any later resize.
    """
    if len(bbox) != 4 or frame_width <= 0 or frame_height <= 0:
        return None
    x, y, box_width, box_height = map(float, bbox)
    x1 = max(0.0, min(frame_width, x))
    y1 = max(0.0, min(frame_height, y))
    x2 = max(0.0, min(frame_width, x + box_width))
    y2 = max(0.0, min(frame_height, y + box_height))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return (
        (x1 + x2) / 2 / frame_width,
        (y1 + y2) / 2 / frame_height,
        (x2 - x1) / frame_width,
        (y2 - y1) / frame_height,
    )


def _export_image(
    source_path: Path,
    destination: Path,
    frame_width: float,
    frame_height: float,
    max_side: int,
) -> str:
    """Write an upright RGB JPEG whose pixel frame matches the annotation frame.

    Phone photos store pixels sideways plus an EXIF orientation tag. Some
    loaders honour the tag and others ignore it, so a label can silently land on
    a rotated image. The EXIF rotation is applied here and the tag is dropped,
    so every loader sees the same upright image. If the EXIF-rotated image does
    not match the annotation frame but the raw pixels do, the raw pixels are
    used. Returns a status string for the preparation report.
    """
    annotation_landscape = frame_width >= frame_height
    with Image.open(source_path) as raw_image:
        raw_image.load()
        upright = ImageOps.exif_transpose(raw_image)
        status = "ok"
        chosen = upright
        if (upright.width >= upright.height) != annotation_landscape:
            if (raw_image.width >= raw_image.height) == annotation_landscape:
                chosen, status = raw_image, "used raw orientation"
            else:
                status = "orientation mismatch"
        if abs(chosen.width / chosen.height - frame_width / frame_height) > 0.02:
            status = "aspect mismatch"
        chosen = chosen.convert("RGB")
        if max_side and max(chosen.size) > max_side:
            scale = max_side / max(chosen.size)
            chosen = chosen.resize(
                (max(1, round(chosen.width * scale)), max(1, round(chosen.height * scale))),
                Image.Resampling.LANCZOS,
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        chosen.save(destination, format="JPEG", quality=95)
    return status


OTHER_CLASS = "Other"
# Merged into "Other" by the reduced taxonomy: annotators used it for unknown items.
ALWAYS_MERGED = {"Unlabeled litter"}


def _class_mapping(
    supercategories: list[str],
    train_counts: Counter[str],
    taxonomy: str,
    top_k: int,
) -> dict[str, str]:
    """Map each TACO supercategory to an output class name.

    ``supercategory`` keeps TACO's 28 supercategories. ``top-k`` keeps the
    ``top_k - 1`` most frequent supercategories in the *training* split and
    merges the long tail (plus ``Unlabeled litter``) into ``Other``. Rare classes
    with a handful of boxes cannot be learned from ~1,000 images and drag mAP
    down while adding confusion.
    """
    if taxonomy == "supercategory":
        return {name: name for name in supercategories}
    ranked = [
        name for name, _ in sorted(train_counts.items(), key=lambda item: (-item[1], item[0]))
        if name not in ALWAYS_MERGED
    ]
    kept = set(ranked[: max(1, top_k - 1)])
    return {name: (name if name in kept else OTHER_CLASS) for name in supercategories}


def prepare_dataset(
    dataset_root: Path,
    output_root: Path,
    seed: int,
    force: bool,
    max_side: int = 1600,
    taxonomy: str = "supercategory",
    top_k: int = 10,
) -> None:
    output_root = output_root.resolve()
    generated_directories = [
        output_root / "images",
        output_root / "labels",
    ]
    if not force and any(
        directory.exists() and any(directory.iterdir())
        for directory in generated_directories
    ):
        raise FileExistsError(
            f"Prepared dataset files already exist under {output_root}. "
            "Use --force to replace the generated images/ and labels/ folders."
        )
    if force:
        for directory in generated_directories:
            if directory.exists():
                shutil.rmtree(directory)

    taco = _load_annotations(dataset_root)
    available, failures = _download_images(dataset_root, taco["images"])
    if len(available) < 3:
        raise RuntimeError(
            f"Only {len(available)} TACO images are available; at least 3 are "
            "needed to create train/val/test splits."
        )

    category_to_supercategory = {
        int(category["id"]): str(category["supercategory"])
        for category in taco["categories"]
    }
    supercategories = sorted(set(category_to_supercategory.values()), key=str.casefold)
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in taco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    splits = _split_ids(list(available), seed)
    train_supercategory_counts: Counter[str] = Counter(
        category_to_supercategory[int(annotation["category_id"])]
        for image_id in splits["train"]
        for annotation in annotations_by_image[image_id]
        if int(annotation["category_id"]) in category_to_supercategory
    )
    mapping = _class_mapping(supercategories, train_supercategory_counts, taxonomy, top_k)
    class_names = sorted(set(mapping.values()) - {OTHER_CLASS}, key=str.casefold)
    if OTHER_CLASS in mapping.values():
        class_names.append(OTHER_CLASS)
    class_to_id = {name: index for index, name in enumerate(class_names)}

    image_info_by_id = {int(item["id"]): item for item in taco["images"]}
    counts: dict[str, Counter[str]] = {name: Counter() for name in splits}
    statuses: Counter[str] = Counter()
    problem_images: list[tuple[str, str]] = []
    for split_name, image_ids in splits.items():
        for done, image_id in enumerate(image_ids, start=1):
            image_info = image_info_by_id[image_id]
            source_path = available[image_id]
            file_name = str(image_info["file_name"])
            relative_path = Path(*PurePosixPath(file_name).parts).with_suffix(".jpg")
            image_destination = output_root / "images" / split_name / relative_path
            label_destination = (
                output_root / "labels" / split_name / relative_path.with_suffix(".txt")
            )
            frame_width = float(image_info["width"])
            frame_height = float(image_info["height"])
            status = _export_image(
                source_path, image_destination, frame_width, frame_height, max_side
            )
            statuses[status] += 1
            if status != "ok":
                problem_images.append((file_name, status))

            label_lines: list[str] = []
            for annotation in annotations_by_image[image_id]:
                supercategory = category_to_supercategory.get(
                    int(annotation["category_id"])
                )
                if supercategory is None:
                    continue
                normalized_box = _convert_bbox(
                    annotation.get("bbox", []), frame_width, frame_height
                )
                if normalized_box is None:
                    continue
                class_name = mapping[supercategory]
                label_lines.append(
                    f"{class_to_id[class_name]} "
                    + " ".join(f"{value:.6f}" for value in normalized_box)
                )
                counts[split_name][class_name] += 1
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            if done % 200 == 0 or done == len(image_ids):
                print(f"Exported {split_name}: {done}/{len(image_ids)} images")

    data_config = {
        "path": str(output_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    if taxonomy != "supercategory":
        data_config["taxonomy"] = {"type": taxonomy, "top_k": top_k,
                                   "mapping": dict(sorted(mapping.items()))}
    config_path = output_root / "data.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data_config, file, sort_keys=False, allow_unicode=True)

    source_report = output_root / "taco_image_sources.csv"
    with source_report.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file_name", "license_id", "flickr_url"])
        for image_info in taco["images"]:
            writer.writerow([
                image_info.get("file_name", ""),
                image_info.get("license", ""),
                image_info.get("flickr_url", ""),
            ])

    print(f"\nYOLO data config: {config_path}")
    print(f"Image source/license report: {source_report}")
    print("Split sizes:", {name: len(ids) for name, ids in splits.items()})
    count_report = output_root / "class_counts.csv"
    with count_report.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", *splits])
        for name in class_names:
            writer.writerow([name, *(counts[split][name] for split in splits)])
    print(f"Object counts per class and split ({count_report}):")
    for name in class_names:
        per_split = ", ".join(f"{split} {counts[split][name]}" for split in splits)
        print(f"  {name}: {per_split}")
    rare = [name for name in class_names if counts["train"][name] < 30]
    if rare:
        print(
            f"\nNote: {len(rare)} classes have fewer than 30 training boxes and will "
            "have unreliable AP: " + ", ".join(rare) + ". Consider --taxonomy top-k."
        )
    print("Image orientation checks:", dict(statuses))
    if problem_images:
        problem_path = output_root / "taco_orientation_report.txt"
        problem_path.write_text(
            "\n".join(f"{name}: {status}" for name, status in problem_images) + "\n",
            encoding="utf-8",
        )
        print(f"Images whose pixels did not match their annotation frame: {problem_path}")
    if failures:
        failure_path = output_root / "taco_download_failures.txt"
        failure_path.write_text(
            "\n".join(f"{name}: {reason}" for name, reason in failures) + "\n",
            encoding="utf-8",
        )
        print(
            f"\nWarning: {len(failures)} images could not be downloaded or read. "
            f"Details: {failure_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download official TACO images and convert COCO boxes to YOLO labels "
            "using TACO's 28 supercategories."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/taco"),
        help="Directory for official annotations.json and downloaded images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("detection"),
        help="YOLO dataset output directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-side",
        type=int,
        default=1600,
        help=(
            "Downscale exported images so the longest side is at most this many "
            "pixels (0 keeps full resolution). TACO originals are up to ~4000 px; "
            "1600 keeps small litter visible at imgsz 1024-1280 while making data "
            "loading several times faster."
        ),
    )
    parser.add_argument(
        "--taxonomy",
        choices=["supercategory", "top-k"],
        default="supercategory",
        help=(
            "supercategory: TACO's 28 supercategories. top-k: keep the most frequent "
            "classes (see --top-k) and merge the long tail into 'Other'."
        ),
    )
    parser.add_argument("--top-k", type=int, default=10,
                        help="Number of output classes for --taxonomy top-k, including Other.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace only the generated output/images and output/labels folders.",
    )
    args = parser.parse_args()
    try:
        prepare_dataset(
            args.dataset_root, args.output, args.seed, args.force,
            max_side=args.max_side, taxonomy=args.taxonomy, top_k=args.top_k,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
