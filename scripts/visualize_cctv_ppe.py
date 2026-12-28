
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("data/raw/cctv-ppe-compliance")
OUTPUT = Path("reports/audits/cctv_ppe_visual_audit.jpg")

CLASSES = [
    "person",
    "hardhat",
    "hardhat_wrong",
    "no_hardhat",
    "vest",
    "vest_wrong",
    "no_vest",
    "gloves",
    "no_gloves",
]

COLORS = [
    (255, 180, 0),
    (0, 200, 0),
    (0, 165, 255),
    (0, 0, 255),
    (255, 0, 180),
    (180, 0, 255),
    (0, 80, 255),
    (255, 255, 0),
    (180, 180, 180),
]

CELL_W = 480
CELL_H = 320
SAMPLES_PER_CLASS = 3

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)


def read_annotations(path):
    annotations = []

    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:])

        annotations.append((class_id, x, y, w, h))

    return annotations


def find_image(image_dir, stem):
    for ext in IMAGE_EXTENSIONS:
        image_path = image_dir / f"{stem}{ext}"

        if image_path.exists():
            return image_path

    return None


def draw_image(image_path, label_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    height, width = image.shape[:2]

    for class_id, x, y, w, h in read_annotations(label_path):
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        color = COLORS[class_id]

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            CLASSES[class_id],
            (max(0, x1), max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    scale = min(CELL_W / width, CELL_H / height)

    resized = cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
    )

    cell = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)

    x_offset = (CELL_W - resized.shape[1]) // 2
    y_offset = (CELL_H - resized.shape[0]) // 2

    cell[
        y_offset:y_offset + resized.shape[0],
        x_offset:x_offset + resized.shape[1],
    ] = resized

    return cell


def select_diverse_samples(candidates):
    if len(candidates) <= SAMPLES_PER_CLASS:
        return candidates

    indices = np.linspace(
        0,
        len(candidates) - 1,
        SAMPLES_PER_CLASS,
        dtype=int,
    )

    return [candidates[i] for i in indices]


def main():
    rows = []

    for class_id, class_name in enumerate(CLASSES):
        candidates = []

        for split in ("train", "val"):
            image_dir = ROOT / "images" / split
            label_dir = ROOT / "labels" / split

            for label_path in sorted(label_dir.glob("*.txt")):
                annotations = read_annotations(label_path)

                if not any(
                    annotation[0] == class_id
                    for annotation in annotations
                ):
                    continue

                image_path = find_image(
                    image_dir,
                    label_path.stem,
                )

                if image_path is not None:
                    candidates.append(
                        (image_path, label_path, split)
                    )

        selected = select_diverse_samples(candidates)
        cells = []

        for image_path, label_path, split in selected:
            cell = draw_image(image_path, label_path)

            if cell is None:
                continue

            cv2.putText(
                cell,
                f"{split} | {image_path.name}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cells.append(cell)

        while len(cells) < SAMPLES_PER_CLASS:
            cells.append(
                np.zeros(
                    (CELL_H, CELL_W, 3),
                    dtype=np.uint8,
                )
            )

        row = np.hstack(cells)

        cv2.putText(
            row,
            f"Class {class_id}: {class_name}",
            (8, CELL_H - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        rows.append(row)

        print(
            f"{class_name}: "
            f"{len(candidates)} available, "
            f"{len(selected)} selected"
        )

    contact_sheet = np.vstack(rows)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(OUTPUT), contact_sheet)

    print(f"\nVisual audit saved: {OUTPUT}")


if __name__ == "__main__":
    main()
