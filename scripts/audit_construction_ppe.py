
from pathlib import Path
from collections import Counter
import hashlib
from collections import defaultdict
import math

ROOT = Path("data/raw/construction-ppe")


CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}

PPE_IDS = {0, 1, 2, 3, 4, 6, 7, 8, 9, 11}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_split(split):
    images_dir = ROOT / "images" / split
    labels_dir = ROOT / "labels" / split

    counts = Counter()
    empty = missing = person_with_ppe = ppe_without_person = 0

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

        has_person = 5 in found
        has_ppe = bool(found & PPE_IDS)

        if has_person and has_ppe:
            person_with_ppe += 1
        elif has_ppe and not has_person:
            ppe_without_person += 1

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {len(images)}")
    print(f"Missing labels: {missing}")
    print(f"Empty labels: {empty}")

    for class_id, name in CLASSES.items():
        print(f"{name}: {counts[class_id]} images")

    print(f"Person + PPE: {person_with_ppe}")
    print(f"PPE without Person: {ppe_without_person}")



def audit_duplicates():
    hashes = defaultdict(list)

    for split in ("train", "val"):
        images_dir = ROOT / "images" / split

        for image in images_dir.iterdir():
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                hashes[digest].append((split, image.name))

    train_duplicates = 0
    val_duplicates = 0
    cross_split_duplicates = 0

    for files in hashes.values():
        splits = [split for split, _ in files]

        if splits.count("train") > 1:
            train_duplicates += 1

        if splits.count("val") > 1:
            val_duplicates += 1

        if "train" in splits and "val" in splits:
            cross_split_duplicates += 1

    print("\n--- DUPLICATE AUDIT ---")
    print(f"Unique image hashes: {len(hashes)}")
    print(f"Train duplicate groups: {train_duplicates}")
    print(f"Val duplicate groups: {val_duplicates}")
    print(f"Cross-split duplicate groups: {cross_split_duplicates}")




def audit_bounding_boxes():
    issues = Counter()
    examples = []

    for split in ("train", "val"):
        labels_dir = ROOT / "labels" / split

        for label in labels_dir.glob("*.txt"):
            for line_number, line in enumerate(
                label.read_text(encoding="utf-8").splitlines(), start=1
            ):
                values = line.split()

                if len(values) != 5:
                    continue

                try:
                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])
                except ValueError:
                    continue

                if class_id not in CLASSES:
                    continue

                reason = None

                if not all(map(math.isfinite, (x, y, w, h))):
                    reason = "Non-finite values"
                elif not (0 <= x <= 1 and 0 <= y <= 1):
                    reason = "Center outside image"
                elif not (0 < w <= 1 and 0 < h <= 1):
                    reason = "Invalid width/height"
                elif (
                    x - w / 2 < 0 or y - h / 2 < 0
                    or x + w / 2 > 1 or y + h / 2 > 1
                ):
                    reason = "Box exceeds image boundary"

                if reason:
                    issues[reason] += 1
                    if len(examples) < 10:
                        examples.append(
                            (split, label.name, line_number, reason)
                        )

    print("\n--- BOUNDING BOX ISSUE DETAILS ---")
    print(f"Total suspicious boxes: {sum(issues.values())}")

    for reason, count in issues.items():
        print(f"{reason}: {count}")

    print("\nFirst 10 examples:")
    for example in examples:
        print(example)




if __name__ == "__main__":
    for split in ("train", "val"):
        audit_split(split)
        
    audit_duplicates()
    audit_bounding_boxes()