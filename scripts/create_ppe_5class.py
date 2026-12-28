
import shutil
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ppe-combined-model-v4"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ppe-combined-model-v4-5class"
)

CLASS_MAP = {
    11: 0,  # Person
    3: 1,   # Hardhat
    8: 2,   # NO-Hardhat
    13: 3,  # Safety Vest
    10: 4,  # NO-Safety Vest
}

CLASS_NAMES = {
    0: "Person",
    1: "Hardhat",
    2: "NO-Hardhat",
    3: "Safety Vest",
    4: "NO-Safety Vest",
}

SPLITS = ("train", "valid", "test")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def create_dataset():
    print("Creating PPE 5-Class Dataset")
    print("-" * 45)

    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE_ROOT}"
        )

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_ROOT}"
        )

    total_images = 0
    class_counts = Counter()
    empty_labels = 0

    for split in SPLITS:
        source_images = SOURCE_ROOT / split / "images"
        source_labels = SOURCE_ROOT / split / "labels"

        if not source_images.is_dir() or not source_labels.is_dir():
            raise FileNotFoundError(
                f"Missing images or labels directory in {split}"
            )

        target_images = OUTPUT_ROOT / split / "images"
        target_labels = OUTPUT_ROOT / split / "labels"

        target_images.mkdir(parents=True)
        target_labels.mkdir(parents=True)

        images = sorted(
            path for path in source_images.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        split_counts = Counter()

        for image_path in images:
            label_path = source_labels / f"{image_path.stem}.txt"

            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Missing label: {label_path}"
                )

            new_annotations = []

            with label_path.open("r", encoding="utf-8") as file:
                for line in file:
                    values = line.split()

                    if not values:
                        continue

                    if len(values) != 5:
                        raise ValueError(
                            f"Invalid annotation in {label_path}: {line}"
                        )

                    old_class_id = int(values[0])

                    if old_class_id in CLASS_MAP:
                        new_class_id = CLASS_MAP[old_class_id]

                        new_annotations.append(
                            f"{new_class_id} {' '.join(values[1:])}"
                        )

                        class_counts[new_class_id] += 1
                        split_counts[new_class_id] += 1

            shutil.copy2(
                image_path,
                target_images / image_path.name
            )

            output_label = target_labels / f"{image_path.stem}.txt"

            with output_label.open("w", encoding="utf-8") as file:
                if new_annotations:
                    file.write("\n".join(new_annotations) + "\n")
                else:
                    empty_labels += 1

            total_images += 1

        print(f"\n{split.upper()}")
        print(f"Images: {len(images)}")

        for class_id, class_name in CLASS_NAMES.items():
            print(f"{class_name}: {split_counts[class_id]}")

    yaml_content = """path: data/processed/ppe-combined-model-v4-5class

train: train/images
val: valid/images
test: test/images

nc: 5

names:
  0: Person
  1: Hardhat
  2: NO-Hardhat
  3: Safety Vest
  4: NO-Safety Vest
"""

    yaml_path = OUTPUT_ROOT / "data.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\n" + "-" * 45)
    print("Dataset creation completed")
    print(f"Total images: {total_images}")
    print(f"Empty labels: {empty_labels}")

    print("\nTotal class annotations:")
    for class_id, class_name in CLASS_NAMES.items():
        print(f"{class_name}: {class_counts[class_id]}")

    print(f"\nOutput: {OUTPUT_ROOT}")


if __name__ == "__main__":
    create_dataset()
