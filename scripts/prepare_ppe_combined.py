
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict, Counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = PROJECT_ROOT / "data" / "raw" / "ppe-combined-model-v4"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "ppe-combined-model-v4"

SPLIT_PRIORITY = {
    "test": 0,
    "valid": 1,
    "train": 2,
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def normalize_label(line):
    """Create a stable key for an annotation row."""

    values = line.split()

    if len(values) != 5:
        raise ValueError(f"Invalid YOLO annotation: {line}")

    class_id = int(values[0])
    coordinates = tuple(round(float(v), 8) for v in values[1:])

    return (class_id, *coordinates)


def prepare_dataset():

    print("\nPPE Combined Dataset Preparation")
    print("-" * 55)

    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_ROOT}")

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists. Remove or rename it manually:\n{OUTPUT_ROOT}"
        )

    # Step 1: Group images by SHA-256

    image_groups = defaultdict(list)

    for split in SPLIT_PRIORITY:

        images_dir = SOURCE_ROOT / split / "images"
        labels_dir = SOURCE_ROOT / split / "labels"

        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing images or labels directory: {split}")

        for image_path in images_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = labels_dir / f"{image_path.stem}.txt"

            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Missing label for image: {image_path}"
                )

            image_hash = calculate_sha256(image_path)

            image_groups[image_hash].append({
                "split": split,
                "image": image_path,
                "label": label_path,
            })

    print(f"Unique image groups: {len(image_groups)}")

    # Step 2: Select one split and merge annotations

    OUTPUT_ROOT.mkdir(parents=True)

    for split in SPLIT_PRIORITY:
        (OUTPUT_ROOT / split / "images").mkdir(parents=True)
        (OUTPUT_ROOT / split / "labels").mkdir(parents=True)

    output_counts = Counter()
    duplicate_groups = 0
    merged_rows = 0

    for group in image_groups.values():

        selected = min(
            group,
            key=lambda item: SPLIT_PRIORITY[item["split"]]
        )

        target_split = selected["split"]

        # Collect unique annotation rows from every copy

        unique_labels = {}

        for item in group:

            with item["label"].open("r", encoding="utf-8") as file:

                for line in file:

                    line = line.strip()

                    if not line:
                        continue

                    key = normalize_label(line)
                    unique_labels.setdefault(key, line)

        if len(group) > 1:
            duplicate_groups += 1

        merged_rows += len(unique_labels)

        # Keep the selected image filename

        target_image = (
            OUTPUT_ROOT / target_split / "images" / selected["image"].name
        )

        target_label = (
            OUTPUT_ROOT / target_split / "labels" /
            f"{selected['image'].stem}.txt"
        )

        if target_image.exists() or target_label.exists():
            raise FileExistsError(
                f"Output filename collision: {selected['image'].name}"
            )

        shutil.copy2(selected["image"], target_image)

        with target_label.open("w", encoding="utf-8") as file:
            if unique_labels:
                file.write("\n".join(unique_labels.values()) + "\n")

        output_counts[target_split] += 1

    # Step 3: Report

    print("\nPreparation completed")
    print("-" * 55)

    for split in SPLIT_PRIORITY:
        print(f"{split}: {output_counts[split]} images")

    print(f"\nDuplicate groups consolidated: {duplicate_groups}")
    print(f"Unique annotation rows written: {merged_rows}")
    print(f"Total output images: {sum(output_counts.values())}")
    print(f"Output directory: {OUTPUT_ROOT}")


if __name__ == "__main__":
    prepare_dataset()
