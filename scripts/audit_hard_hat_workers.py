
from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/hard-hat-workers")

CLASSES = {
    0: "head",
    1: "helmet",
    2: "person",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_split(split):
    images_dir = ROOT / split / "images"
    labels_dir = ROOT / split / "labels"

    counts = Counter()
    empty = missing = person_helmet = helmet_without_person = 0

    images = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image in images:
        label = labels_dir / f"{image.stem}.txt"

        if not label.is_file():
            missing += 1
            continue

        found = set()

        for line in label.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) == 5:
                found.add(int(values[0]))

        if not found:
            empty += 1
            continue

        for class_id in found:
            if class_id in CLASSES:
                counts[class_id] += 1

        has_person = 2 in found
        has_helmet = 1 in found

        if has_person and has_helmet:
            person_helmet += 1
        elif has_helmet and not has_person:
            helmet_without_person += 1

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {len(images)}")
    print(f"Missing labels: {missing}")
    print(f"Empty labels: {empty}")

    for class_id, name in CLASSES.items():
        print(f"{name}: {counts[class_id]} images")

    print(f"Person + Helmet: {person_helmet}")
    print(f"Helmet without Person: {helmet_without_person}")


if __name__ == "__main__":
    for split in ("train", "valid", "test"):
        audit_split(split)
