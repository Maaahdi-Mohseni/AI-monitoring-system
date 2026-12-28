
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np


ROOT = Path("data/raw/construction-ppe")
OUTPUT = Path("reports/audits/construction_boundary_boxes.jpg")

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

TARGET_CLASSES = {0, 2, 5, 6, 11}

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CELL_W, CELL_H = 400, 300
COLUMNS = 4


def find_image(directory, stem):
    for ext in EXTENSIONS:
        path = directory / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def main():
    affected = defaultdict(list)
    class_counts = Counter()
    total = 0

    for split in ("train", "val"):
        image_dir = ROOT / "images" / split
        label_dir = ROOT / "labels" / split

        for label_path in label_dir.glob("*.txt"):
            image_path = find_image(image_dir, label_path.stem)
            if image_path is None:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            height, width = image.shape[:2]

            for line_number, line in enumerate(
                label_path.read_text().splitlines(), start=1
            ):
                parts = line.split()
                if len(parts) != 5:
                    continue

                class_id = int(float(parts[0]))
                if class_id not in TARGET_CLASSES:
                    continue
                x, y, w, h = map(float, parts[1:])

                x1, y1 = x - w / 2, y - h / 2
                x2, y2 = x + w / 2, y + h / 2

                if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                    affected[(split, image_path)].append(
                        (class_id, x, y, w, h, line_number)
                    )
                    class_counts[class_id] += 1
                    total += 1

    print(f"Boundary-crossing boxes: {total}")
    print(f"Images containing them: {len(affected)}")

    print("\nBy class:")
    for class_id, count in sorted(class_counts.items()):
        print(f"{CLASSES.get(class_id, class_id)}: {count}")

    if not affected:
        print("No boundary-crossing boxes found.")
        return

    tiles = []

    for (split, image_path), bad_boxes in sorted(
        affected.items(), key=lambda item: (item[0][0], item[0][1].name)
    ):
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]

        label_path = (
            ROOT / "labels" / split / f"{image_path.stem}.txt"
        )

        bad_lines = {box[5] for box in bad_boxes}

        for line_number, line in enumerate(
            label_path.read_text().splitlines(), start=1
        ):
            parts = line.split()
            if len(parts) != 5:
                continue

            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            color = (0, 0, 255) if line_number in bad_lines else (0, 200, 0)

            p1 = (max(0, x1), max(0, y1))
            p2 = (min(width - 1, x2), min(height - 1, y2))

            cv2.rectangle(image, p1, p2, color, 2)

            if line_number in bad_lines:
                cv2.putText(
                    image,
                    CLASSES.get(class_id, str(class_id)),
                    (p1[0], max(18, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        scale = min(CELL_W / width, (CELL_H - 30) / height)
        resized = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
        )

        tile = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        ox = (CELL_W - resized.shape[1]) // 2
        oy = (CELL_H - 30 - resized.shape[0]) // 2

        tile[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized

        caption = f"{split} | {image_path.name} | {len(bad_boxes)} box(es)"
        cv2.putText(
            tile, caption, (5, CELL_H - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
        )

        tiles.append(tile)

    rows = []

    for start in range(0, len(tiles), COLUMNS):
        row_tiles = tiles[start:start + COLUMNS]

        while len(row_tiles) < COLUMNS:
            row_tiles.append(
                np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
            )

        rows.append(np.hstack(row_tiles))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT), np.vstack(rows))

    print(f"\nReport saved: {OUTPUT}")


if __name__ == "__main__":
    main()
    