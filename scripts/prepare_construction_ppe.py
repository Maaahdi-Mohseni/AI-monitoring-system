import json
import shutil
from pathlib import Path

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/construction-ppe"
OUTPUT = ROOT / "data/processed/construction-ppe-5class"

CLASS_MAP = {
    5: 0,   # Person
    0: 1,   # helmet -> Hardhat
    6: 2,   # no_helmet
    2: 3,   # vest -> Safety Vest
    11: 4,  # no_vest
}

CLASS_NAMES = [
    "Person",
    "Hardhat",
    "NO-Hardhat",
    "Safety Vest",
    "NO-Safety Vest",
]

SPLITS = ["train", "val"]


def convert_label(label_path, image_path, output_path, stats):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")

    height, width = image.shape[:2]
    converted = []

    for line_number, line in enumerate(
        label_path.read_text().splitlines(), start=1
    ):
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid label: {label_path}:{line_number}")

        class_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])

        if class_id not in range(12):
            raise ValueError(f"Unknown class ID: {class_id}")

        if not all(map(lambda v: abs(v) != float("inf") and v == v,
                       [x, y, w, h])):
            raise ValueError(f"Non-finite coordinates: {label_path}")

        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid box dimensions: {label_path}")

        if class_id not in CLASS_MAP:
            stats["ignored_annotations"] += 1
            continue

        # Convert normalized center coordinates to corners.
        x1 = (x - w / 2) * width
        y1 = (y - h / 2) * height
        x2 = (x + w / 2) * width
        y2 = (y + h / 2) * height

        # Clip to visible image boundaries.
        clipped = (
            max(0.0, x1),
            max(0.0, y1),
            min(float(width), x2),
            min(float(height), y2),
        )

        cx1, cy1, cx2, cy2 = clipped

        if cx2 <= cx1 or cy2 <= cy1:
            raise ValueError(
                f"Box has no visible area: {label_path}:{line_number}"
            )

        if clipped != (x1, y1, x2, y2):
            stats["clipped_boxes"] += 1

        new_x = ((cx1 + cx2) / 2) / width
        new_y = ((cy1 + cy2) / 2) / height
        new_w = (cx2 - cx1) / width
        new_h = (cy2 - cy1) / height

        new_class = CLASS_MAP[class_id]

        converted.append(
            f"{new_class} {new_x:.8f} {new_y:.8f} "
            f"{new_w:.8f} {new_h:.8f}"
        )

        stats["class_counts"][CLASS_NAMES[new_class]] += 1

    output_path.write_text(
        "\n".join(converted) + ("\n" if converted else "")
    )


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Move it or remove it manually."
        )

    source_yaml = yaml.safe_load(
        (SOURCE / "data.yaml").read_text()
    )

    expected_names = {
        0: "helmet",
        2: "vest",
        5: "Person",
        6: "no_helmet",
        11: "no_vest",
    }

    source_names = source_yaml["names"]

    for class_id, expected_name in expected_names.items():
        actual_name = (
            source_names[class_id]
            if isinstance(source_names, list)
            else source_names[class_id]
        )
        if actual_name != expected_name:
            raise ValueError(
                f"Unexpected class {class_id}: {actual_name}"
            )

    stats = {
        "images": {},
        "class_counts": {name: 0 for name in CLASS_NAMES},
        "ignored_annotations": 0,
        "clipped_boxes": 0,
    }

    for split in SPLITS:
        image_dir = SOURCE / "images" / split
        label_dir = SOURCE / "labels" / split

        images = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        labels = {p.stem: p for p in label_dir.glob("*.txt")}

        image_stems = {p.stem for p in images}

        if image_stems != set(labels):
            raise ValueError(f"Image/label mismatch in {split}")

        out_images = OUTPUT / "images" / split
        out_labels = OUTPUT / "labels" / split

        out_images.mkdir(parents=True)
        out_labels.mkdir(parents=True)

        for image_path in images:
            label_path = labels[image_path.stem]

            shutil.copy2(image_path, out_images / image_path.name)

            convert_label(
                label_path,
                image_path,
                out_labels / f"{image_path.stem}.txt",
                stats,
            )

        stats["images"][split] = len(images)

    processed_yaml = {
        "path": str(OUTPUT.relative_to(ROOT)),
        "train": "images/train",
        "val": "images/val",
        "nc": 5,
        "names": CLASS_NAMES,
    }

    (OUTPUT / "data.yaml").write_text(
        yaml.safe_dump(
            processed_yaml,
            sort_keys=False,
            allow_unicode=True,
        )
    )

    (OUTPUT / "preparation_report.json").write_text(
        json.dumps(stats, indent=2)
    )

    print(json.dumps(stats, indent=2))
    print(f"\nProcessed dataset created at: {OUTPUT}")


if __name__ == "__main__":
    main()