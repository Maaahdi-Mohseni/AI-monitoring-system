
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import math
import cv2


ROOT = Path("data/raw/cctv-ppe-compliance")

SPLITS = ("train", "val")

CLASSES = {
    0: "person",
    1: "hardhat",
    2: "hardhat_wrong",
    3: "no_hardhat",
    4: "vest",
    5: "vest_wrong",
    6: "no_vest",
    7: "gloves",
    8: "no_gloves",
}

# Classes related to the current project scope.
PPE_CLASSES = {1, 2, 3, 4, 5, 6}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def get_images(directory):
    return {
        path.stem: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def parse_label(label_path):
    annotations = []
    errors = []
    boundary_boxes = 0

    if not label_path.exists():
        return annotations, errors, boundary_boxes

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            errors.append(f"Line {line_number}: expected 5 values")
            continue

        try:
            class_value = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"Line {line_number}: non-numeric value")
            continue

        if (
            not math.isfinite(class_value)
            or not class_value.is_integer()
        ):
            errors.append(f"Line {line_number}: invalid class ID")
            continue

        class_id = int(class_value)

        if class_id not in CLASSES:
            errors.append(f"Line {line_number}: unknown class ID {class_id}")
            continue

        x, y, width, height = coords

        if not all(math.isfinite(value) for value in coords):
            errors.append(f"Line {line_number}: NaN or infinite coordinate")
            continue

        if not (0 <= x <= 1 and 0 <= y <= 1):
            errors.append(f"Line {line_number}: center outside normalized range")
            continue

        if not (0 < width <= 1 and 0 < height <= 1):
            errors.append(f"Line {line_number}: invalid width or height")
            continue

        if (
            x - width / 2 < 0
            or y - height / 2 < 0
            or x + width / 2 > 1
            or y + height / 2 > 1
        ):
            boundary_boxes += 1

        annotations.append(class_id)

    return annotations, errors, boundary_boxes


def audit_split(split):
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = get_images(image_dir)
    labels = {
        path.stem: path
        for path in label_dir.glob("*.txt")
        if path.is_file()
    }

    missing_labels = set(images) - set(labels)
    orphan_labels = set(labels) - set(images)

    class_instances = Counter()
    class_images = Counter()
    errors = []
    boundary_boxes = 0
    empty_labels = 0
    corrupt_images = []

    person_images = set()
    ppe_images = set()

    valid_annotation_count = 0

    for stem, image_path in images.items():
        image = cv2.imread(str(image_path))

        if image is None:
            corrupt_images.append(stem)

        label_path = labels.get(stem)

        if label_path is None:
            continue

        annotations, label_errors, boundaries = parse_label(label_path)

        errors.extend(
            (stem, error) for error in label_errors
        )

        boundary_boxes += boundaries

        if not label_path.read_text(encoding="utf-8").strip():
            empty_labels += 1

        valid_annotation_count += len(annotations)

        present_classes = set(annotations)

        for class_id in annotations:
            class_instances[class_id] += 1

        for class_id in present_classes:
            class_images[class_id] += 1

        if 0 in present_classes:
            person_images.add(stem)

        if present_classes & PPE_CLASSES:
            ppe_images.add(stem)

    print(f"\n{'=' * 55}")
    print(f"SPLIT: {split.upper()}")
    print("=" * 55)

    print(f"Images: {len(images)}")
    print(f"Label files: {len(labels)}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Orphan labels: {len(orphan_labels)}")
    print(f"Empty labels: {empty_labels}")
    print(f"Corrupt images: {len(corrupt_images)}")

    print(f"\nValid annotations: {valid_annotation_count}")
    print(f"Invalid annotation lines: {len(errors)}")
    print(f"Boundary-crossing boxes: {boundary_boxes}")

    print("\nClass distribution:")

    for class_id, class_name in CLASSES.items():
        print(
            f"{class_name:15}"
            f" | instances: {class_instances[class_id]:5}"
            f" | images: {class_images[class_id]:5}"
        )

    print("\nImage-level co-occurrence:")
    print(f"Person images: {len(person_images)}")
    print(f"PPE images: {len(ppe_images)}")
    print(f"Person + PPE images: {len(person_images & ppe_images)}")
    print(f"Person only images: {len(person_images - ppe_images)}")
    print(f"PPE without Person annotation: {len(ppe_images - person_images)}")

    return images, labels


def audit_duplicates(split_images):
    hashes = defaultdict(list)

    for split, images in split_images.items():
        for stem, image_path in images.items():
            digest = sha256(image_path.read_bytes()).hexdigest()
            hashes[digest].append((split, stem))

    duplicate_groups = [
        entries for entries in hashes.values()
        if len(entries) > 1
    ]

    cross_split_groups = [
        entries for entries in duplicate_groups
        if len({split for split, _ in entries}) > 1
    ]

    print(f"\n{'=' * 55}")
    print("DUPLICATE AUDIT")
    print("=" * 55)

    print(f"Unique image hashes: {len(hashes)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Cross-split duplicate groups: {len(cross_split_groups)}")

    if cross_split_groups:
        print("\nCross-split duplicate examples:")

        for entries in cross_split_groups[:10]:
            print(entries)


def main():
    split_images = {}

    for split in SPLITS:
        images, _ = audit_split(split)
        split_images[split] = images

    audit_duplicates(split_images)

    print("\nAudit completed. No files were modified.")


if __name__ == "__main__":
    main()
