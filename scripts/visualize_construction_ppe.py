
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("data/raw/construction-ppe")
OUTPUT = Path("reports/audits/construction_ppe_visual_audit.jpg")

CLASSES = {
    0: "helmet",
    2: "vest",
    5: "Person",
    6: "no_helmet",
    11: "no_vest",
}

COLORS = {
    0: (0, 200, 0),
    2: (255, 0, 180),
    5: (255, 180, 0),
    6: (0, 0, 255),
    11: (0, 165, 255),
}

SAMPLES_PER_CLASS = 3
CELL_W, CELL_H = 480, 320


def read_labels(path):
    results = []

    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))
        if class_id not in CLASSES:
            continue

        x, y, w, h = map(float, parts[1:])
        results.append((class_id, x, y, w, h))

    return results


def select_samples(candidates):
    if len(candidates) <= SAMPLES_PER_CLASS:
        return candidates

    indices = np.linspace(
        0, len(candidates) - 1,
        SAMPLES_PER_CLASS,
        dtype=int,
    )
    return [candidates[i] for i in indices]


def draw_sample(image_path, label_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    height, width = image.shape[:2]

    for class_id, x, y, w, h in read_labels(label_path):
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
    ox = (CELL_W - resized.shape[1]) // 2
    oy = (CELL_H - resized.shape[0]) // 2
    cell[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized

    return cell


def main():
    rows = []

    for class_id, class_name in CLASSES.items():
        candidates = []

        for split in ("train", "val"):
            image_dir = ROOT / "images" / split
            label_dir = ROOT / "labels" / split

            for label_path in sorted(label_dir.glob("*.txt")):
                annotations = read_labels(label_path)

                if not any(a[0] == class_id for a in annotations):
                    continue

                image_path = image_dir / f"{label_path.stem}.jpg"

                if not image_path.exists():
                    image_path = image_dir / f"{label_path.stem}.png"

                if image_path.exists():
                    candidates.append((image_path, label_path, split))

        selected = select_samples(candidates)
        cells = []

        for image_path, label_path, split in selected:
            cell = draw_sample(image_path, label_path)

            if cell is not None:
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
            cells.append(np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8))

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
        print(f"{class_name}: {len(candidates)} available")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT), np.vstack(rows))

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
