import cv2
from pathlib import Path
from collections import Counter
import hashlib
from collections import defaultdict

CLASS_NAMES = [
    "Fall-Detected",
    "Gloves",
    "Goggles",
    "Hardhat",
    "Ladder",
    "Mask",
    "NO-Gloves",
    "NO-Goggles",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
]

# Dataset paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "ppe-combined-model-v4"

SPLITS = ["train", "valid", "test"]


def audit_dataset_inventory():
    """
    Count images and label files in each dataset split.
    """

    print("\nPPE Combined Dataset Inventory Audit")
    print("-" * 45)

    total_images = 0
    total_labels = 0

    for split in SPLITS:

        split_dir = DATASET_ROOT / split

        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        image_files = [
            file for file in images_dir.iterdir()
            if file.is_file()
        ]

        label_files = list(labels_dir.glob("*.txt"))

        image_count = len(image_files)
        label_count = len(label_files)

        total_images += image_count
        total_labels += label_count

        print(f"\n{split.upper()}")
        print(f"Images: {image_count}")
        print(f"Labels: {label_count}")

    print("\nOverall Summary")
    print("-" * 45)
    print(f"Total images: {total_images}")
    print(f"Total labels: {total_labels}")
    
    
    

def audit_image_label_matching():
    """
    Check image and label file matching in all dataset splits.
    """

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    print("\nPPE Combined Image-Label Matching Audit")
    print("-" * 45)

    total_missing_labels = 0
    total_orphan_labels = 0

    for split in SPLITS:

        images_dir = DATASET_ROOT / split / "images"
        labels_dir = DATASET_ROOT / split / "labels"

        image_files = [
            file for file in images_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        label_files = list(labels_dir.glob("*.txt"))

        image_stems = {
            file.stem for file in image_files
        }

        label_stems = {
            file.stem for file in label_files
        }

        missing_labels = image_stems - label_stems
        orphan_labels = label_stems - image_stems

        total_missing_labels += len(missing_labels)
        total_orphan_labels += len(orphan_labels)

        print(f"\n{split.upper()}")
        print(f"Images: {len(image_files)}")
        print(f"Labels: {len(label_files)}")
        print(f"Images without labels: {len(missing_labels)}")
        print(f"Labels without images: {len(orphan_labels)}")

        if missing_labels:
            print("\nMissing label examples:")

            for name in sorted(missing_labels)[:10]:
                print(f"- {name}")

        if orphan_labels:
            print("\nOrphan label examples:")

            for name in sorted(orphan_labels)[:10]:
                print(f"- {name}")

    print("\nOverall Matching Summary")
    print("-" * 45)
    print(f"Total missing labels: {total_missing_labels}")
    print(f"Total orphan labels: {total_orphan_labels}")
    
    


def audit_yolo_annotations():
    """
    Validate YOLO annotation format, class IDs,
    normalized coordinates, and bounding box boundaries.
    """

    number_of_classes = len(CLASS_NAMES)

    total_label_files = 0
    empty_label_files = 0
    total_annotations = 0

    invalid_format = []
    invalid_class_ids = []
    invalid_coordinates = []

    for split in SPLITS:

        labels_dir = DATASET_ROOT / split / "labels"
        label_files = list(labels_dir.glob("*.txt"))

        for label_file in label_files:

            total_label_files += 1

            with label_file.open("r", encoding="utf-8") as file:
                lines = file.readlines()

            if not lines:
                empty_label_files += 1
                continue

            for line_number, line in enumerate(lines, start=1):

                parts = line.strip().split()

                # Check YOLO annotation format
                if len(parts) != 5:
                    invalid_format.append(
                        f"{label_file.name}, line {line_number}"
                    )
                    continue

                try:
                    class_id = int(parts[0])

                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    box_width = float(parts[3])
                    box_height = float(parts[4])

                except ValueError:
                    invalid_format.append(
                        f"{label_file.name}, line {line_number}"
                    )
                    continue

                total_annotations += 1

                # Check class ID
                if not 0 <= class_id < number_of_classes:
                    invalid_class_ids.append(
                        f"{label_file.name}, line {line_number}: {class_id}"
                    )

                # Check normalized coordinates
                coordinates = [
                    x_center,
                    y_center,
                    box_width,
                    box_height
                ]

                if not all(
                    0 <= value <= 1
                    for value in coordinates
                ):
                    invalid_coordinates.append(
                        f"{label_file.name}, line {line_number}: "
                        "coordinates outside [0, 1]"
                    )
                    continue

                # Check positive bounding box dimensions
                if box_width <= 0 or box_height <= 0:
                    invalid_coordinates.append(
                        f"{label_file.name}, line {line_number}: "
                        "non-positive bounding box dimensions"
                    )
                    continue

                # Calculate bounding box boundaries
                x_min = x_center - box_width / 2
                x_max = x_center + box_width / 2

                y_min = y_center - box_height / 2
                y_max = y_center + box_height / 2

                # Check whether bounding box is inside the image
                if (
                    x_min < 0
                    or y_min < 0
                    or x_max > 1
                    or y_max > 1
                ):
                    invalid_coordinates.append(
                        f"{label_file.name}, line {line_number}: "
                        "bounding box outside image boundaries"
                    )

    # Print audit report
    print("\nPPE Combined YOLO Annotation Audit")
    print("---------------------------------------------")

    print(f"Total label files: {total_label_files}")
    print(f"Empty label files: {empty_label_files}")
    print(f"Total annotations: {total_annotations}")

    print(f"Invalid format: {len(invalid_format)}")
    print(f"Invalid class IDs: {len(invalid_class_ids)}")
    print(f"Invalid coordinates: {len(invalid_coordinates)}")

    if invalid_format:
        print("\nInvalid Format Examples:")
        for issue in invalid_format[:10]:
            print(f"- {issue}")

    if invalid_class_ids:
        print("\nInvalid Class ID Examples:")
        for issue in invalid_class_ids[:10]:
            print(f"- {issue}")

    if invalid_coordinates:
        print("\nInvalid Coordinate Examples:")
        for issue in invalid_coordinates[:10]:
            print(f"- {issue}")




def audit_class_distribution():
    """
    Count annotations for each class across all dataset splits.
    """

    class_names = [
        "Fall-Detected",
        "Gloves",
        "Goggles",
        "Hardhat",
        "Ladder",
        "Mask",
        "NO-Gloves",
        "NO-Goggles",
        "NO-Hardhat",
        "NO-Mask",
        "NO-Safety Vest",
        "Person",
        "Safety Cone",
        "Safety Vest",
    ]

    in_scope_classes = {
        "Person",
        "Hardhat",
        "NO-Hardhat",
        "Safety Vest",
        "NO-Safety Vest",
    }

    class_counter = Counter()

    for split in SPLITS:
        labels_dir = DATASET_ROOT / split / "labels"

        for label_file in labels_dir.glob("*.txt"):
            with label_file.open("r", encoding="utf-8") as file:
                for line in file:
                    parts = line.strip().split()

                    if len(parts) != 5:
                        continue

                    try:
                        class_id = int(parts[0])
                    except ValueError:
                        continue

                    if 0 <= class_id < len(class_names):
                        class_counter[class_id] += 1

    total_annotations = sum(class_counter.values())

    print("\nPPE Combined Class Distribution Audit")
    print("-------------------------------------")
    print(f"Total annotations: {total_annotations}")

    for class_id, class_name in enumerate(class_names):
        count = class_counter[class_id]

        percentage = (
            (count / total_annotations) * 100
            if total_annotations > 0
            else 0
        )

        scope_status = (
            " [IN SCOPE]"
            if class_name in in_scope_classes
            else ""
        )

        print(
            f"{class_id:2} | {class_name:18} | "
            f"{count:7} | {percentage:6.2f}%{scope_status}"
        )




def audit_split_class_distribution():

    print("\nPPE Combined Split Class Distribution Audit")
    print("---------------------------------------------")

    for split in SPLITS:

        class_counter = Counter()
        labels_dir = DATASET_ROOT / split / "labels"

        for label_file in labels_dir.glob("*.txt"):

            with label_file.open("r", encoding="utf-8") as file:
                for line in file:

                    parts = line.strip().split()

                    if len(parts) != 5:
                        continue

                    class_id = int(parts[0])

                    if 0 <= class_id < len(CLASS_NAMES):
                        class_counter[class_id] += 1

        total = sum(class_counter.values())

        print(f"\n{split.upper()}")
        print(f"Total annotations: {total}")

        for class_id, class_name in enumerate(CLASS_NAMES):

            count = class_counter[class_id]
            percentage = count / total * 100 if total else 0

            print(
                f"{class_id:2} | "
                f"{class_name:18} | "
                f"{count:7} | "
                f"{percentage:6.2f}%"
            )




def audit_image_integrity():
    """
    Check whether dataset images can be successfully
    opened and decoded by OpenCV.
    """

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    total_images = 0
    total_corrupted = 0

    print("\nPPE Combined Image Integrity Audit")
    print("---------------------------------------------")

    for split in SPLITS:

        images_dir = DATASET_ROOT / split / "images"

        image_files = [
            path for path in images_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in image_extensions
        ]

        corrupted_images = []

        for image_path in image_files:

            image = cv2.imread(str(image_path))

            if image is None:
                corrupted_images.append(image_path.name)

        total_images += len(image_files)
        total_corrupted += len(corrupted_images)

        print(f"\n{split.upper()}")
        print(f"Total images: {len(image_files)}")
        print(f"Corrupted images: {len(corrupted_images)}")

        if corrupted_images:
            print("Corrupted image examples:")

            for image_name in corrupted_images[:10]:
                print(f"- {image_name}")

    print("\nOverall Image Integrity Summary")
    print("---------------------------------------------")
    print(f"Total images checked: {total_images}")
    print(f"Total corrupted images: {total_corrupted}")
    print(f"Readable images: {total_images - total_corrupted}")




def audit_duplicate_images():

    print("\nPPE Combined Duplicate Images Audit")
    print("-" * 50)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    hash_map = defaultdict(list)

    total_images = 0

    for split in SPLITS:

        images_dir = DATASET_ROOT / split / "images"

        for image_path in images_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in image_extensions:
                continue

            total_images += 1

            sha256 = hashlib.sha256()

            with image_path.open("rb") as image_file:

                for chunk in iter(
                    lambda: image_file.read(1024 * 1024),
                    b""
                ):
                    sha256.update(chunk)

            image_hash = sha256.hexdigest()

            hash_map[image_hash].append(
                (split, image_path.name)
            )

    duplicate_groups = {
        image_hash: files
        for image_hash, files in hash_map.items()
        if len(files) > 1
    }

    cross_split_groups = {
        image_hash: files
        for image_hash, files in duplicate_groups.items()
        if len({split for split, _ in files}) > 1
    }

    within_split_groups = {
        image_hash: files
        for image_hash, files in duplicate_groups.items()
        if any(
            sum(1 for split, _ in files if split == current_split) > 1
            for current_split in SPLITS
        )
    }

    duplicate_extra_files = sum(
        len(files) - 1
        for files in duplicate_groups.values()
    )

    print(f"Total images checked: {total_images}")
    print(f"Unique image hashes: {len(hash_map)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Duplicate files beyond first copy: {duplicate_extra_files}")
    print(f"Within-split duplicate groups: {len(within_split_groups)}")
    print(f"Cross-split duplicate groups: {len(cross_split_groups)}")

    if cross_split_groups:

        print("\nCross-Split Duplicate Examples:")

        for files in list(cross_split_groups.values())[:10]:

            for split, filename in files:
                print(f"  {split}: {filename}")

            print("-" * 30)

    if within_split_groups:

        print("\nWithin-Split Duplicate Examples:")

        for files in list(within_split_groups.values())[:10]:

            for split, filename in files:
                print(f"  {split}: {filename}")

            print("-" * 30)

    if not duplicate_groups:
        print("\nNo exact duplicate images found.")

    print("\nDuplicate audit completed.")





def audit_duplicate_label_consistency():

    print("\nPPE Combined Duplicate Label Consistency Audit")
    print("-" * 55)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    hash_map = defaultdict(list)

    # Step 1: Group identical images using SHA-256

    for split in SPLITS:

        images_dir = DATASET_ROOT / split / "images"
        labels_dir = DATASET_ROOT / split / "labels"

        for image_path in images_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in image_extensions:
                continue

            sha256 = hashlib.sha256()

            with image_path.open("rb") as image_file:

                for chunk in iter(
                    lambda: image_file.read(1024 * 1024),
                    b""
                ):
                    sha256.update(chunk)

            image_hash = sha256.hexdigest()

            label_path = labels_dir / f"{image_path.stem}.txt"

            hash_map[image_hash].append(
                (split, image_path.name, label_path)
            )

    # Step 2: Keep only duplicate image groups

    duplicate_groups = {
        image_hash: files
        for image_hash, files in hash_map.items()
        if len(files) > 1
    }

    # Step 3: Normalize label content

    def normalize_label(label_path):

        normalized_lines = []

        with label_path.open("r", encoding="utf-8") as label_file:

            for line in label_file:

                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid label format: {label_path}"
                    )

                class_id = int(parts[0])

                coordinates = [
                    f"{float(value):.8f}"
                    for value in parts[1:]
                ]

                normalized_lines.append(
                    (class_id, *coordinates)
                )

        return tuple(sorted(normalized_lines))

    # Step 4: Compare labels inside each duplicate group

    consistent_groups = 0
    inconsistent_groups = 0
    missing_label_groups = 0
    invalid_label_groups = 0

    cross_split_consistent = 0
    cross_split_inconsistent = 0

    mismatch_examples = []

    for files in duplicate_groups.values():

        normalized_labels = []

        group_has_issue = False

        for split, image_name, label_path in files:

            if not label_path.is_file():

                missing_label_groups += 1
                group_has_issue = True

                if len(mismatch_examples) < 10:
                    mismatch_examples.append(
                        f"Missing label: {split}/{image_name}"
                    )

                continue

            try:

                normalized = normalize_label(label_path)
                normalized_labels.append(normalized)

            except (ValueError, OSError) as error:

                invalid_label_groups += 1
                group_has_issue = True

                if len(mismatch_examples) < 10:
                    mismatch_examples.append(str(error))

        if group_has_issue:
            continue

        labels_are_equal = all(
            label == normalized_labels[0]
            for label in normalized_labels
        )

        splits_in_group = {
            split for split, _, _ in files
        }

        is_cross_split = len(splits_in_group) > 1

        if labels_are_equal:

            consistent_groups += 1

            if is_cross_split:
                cross_split_consistent += 1

        else:

            inconsistent_groups += 1

            if is_cross_split:
                cross_split_inconsistent += 1

            if len(mismatch_examples) < 10:

                mismatch_examples.append(
                    "Different labels: "
                    + ", ".join(
                        f"{split}/{image_name}"
                        for split, image_name, _ in files
                    )
                )

    # Step 5: Print results

    print(f"Duplicate image groups: {len(duplicate_groups)}")

    print(f"Consistent label groups: {consistent_groups}")
    print(f"Inconsistent label groups: {inconsistent_groups}")

    print(f"Cross-split consistent groups: {cross_split_consistent}")
    print(f"Cross-split inconsistent groups: {cross_split_inconsistent}")

    print(f"Missing label groups: {missing_label_groups}")
    print(f"Invalid label groups: {invalid_label_groups}")

    if mismatch_examples:

        print("\nIssue Examples:")

        for example in mismatch_examples:
            print(f"- {example}")

    print("\nDuplicate label consistency audit completed.")





def visualize_duplicate_annotation_example():

    print("\nDuplicate Annotation Visualization")
    print("-" * 45)

    image_name = (
        "ppe_0232_jpg.rf."
        "04464ca97202cb4c1b0128c501cc5141.jpg"
    )

    label_names = [
        "ppe_0232_jpg.rf."
        "04464ca97202cb4c1b0128c501cc5141.txt",

        "ppe_0232_jpg.rf."
        "08223843a88d2a7875659320f4e87ef4.txt"
    ]

    images_dir = DATASET_ROOT / "train" / "images"
    labels_dir = DATASET_ROOT / "train" / "labels"

    image_path = images_dir / image_name

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Could not read image.")
        return

    height, width = image.shape[:2]

    annotation_styles = [
        ("Label 1", (0, 0, 255)),
        ("Label 2", (0, 255, 0))
    ]

    for label_name, (group_name, color) in zip(
        label_names, annotation_styles
    ):

        label_path = labels_dir / label_name

        if not label_path.is_file():
            print(f"Missing label: {label_name}")
            return

        with label_path.open("r", encoding="utf-8") as file:

            for line in file:

                parts = line.split()

                if len(parts) != 5:
                    print(f"Invalid annotation: {label_name}")
                    return

                class_id = int(parts[0])

                x_center, y_center, box_width, box_height = map(
                    float, parts[1:]
                )

                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)

                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                class_name = CLASS_NAMES[class_id]

                cv2.putText(
                    image,
                    f"{group_name}: {class_name}",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

    output_dir = PROJECT_ROOT / "reports" / "dataset-audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ppe_0232_annotation_comparison.jpg"

    success = cv2.imwrite(str(output_path), image)

    if success:
        print(f"Visualization saved: {output_path}")
    else:
        print("ERROR: Could not save visualization.")





def audit_duplicate_split_impact():

    print("\nPPE Combined Duplicate Split Impact Audit")
    print("-" * 55)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    hash_map = defaultdict(list)

    # Step 1: Calculate SHA-256 for all images

    for split in SPLITS:

        images_dir = DATASET_ROOT / split / "images"

        for image_path in images_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in image_extensions:
                continue

            sha256 = hashlib.sha256()

            with image_path.open("rb") as image_file:

                for chunk in iter(
                    lambda: image_file.read(1024 * 1024),
                    b""
                ):
                    sha256.update(chunk)

            image_hash = sha256.hexdigest()

            hash_map[image_hash].append(split)

    # Step 2: Find duplicate groups

    duplicate_groups = {
        image_hash: splits
        for image_hash, splits in hash_map.items()
        if len(splits) > 1
    }

    # Step 3: Count duplicate distribution

    split_patterns = Counter()

    within_split = Counter()

    cross_split_groups = 0

    for splits in duplicate_groups.values():

        split_counts = Counter(splits)

        pattern = tuple(sorted(split_counts.keys()))

        split_patterns[pattern] += 1

        for split, count in split_counts.items():

            if count > 1:
                within_split[split] += 1

        if len(split_counts) > 1:
            cross_split_groups += 1

    # Step 4: Print results

    print(f"Total images checked: {sum(len(v) for v in hash_map.values())}")

    print(f"Unique image hashes: {len(hash_map)}")

    print(f"Duplicate groups: {len(duplicate_groups)}")

    print("\nWithin-Split Duplicate Groups:")

    for split in SPLITS:

        print(f"{split}: {within_split[split]}")

    print("\nDuplicate Split Patterns:")

    for pattern, count in sorted(split_patterns.items()):

        print(
            f"{' + '.join(pattern)}: {count}"
        )

    print(f"\nTotal Cross-Split Duplicate Groups: {cross_split_groups}")

    print("\nSplit impact audit completed.")



if __name__ == "__main__":
    # audit_dataset_inventory()
    # audit_image_label_matching()
    # audit_yolo_annotations()
    # audit_class_distribution()
    # audit_split_class_distribution()
    # audit_image_integrity()
    # audit_duplicate_images()
    # audit_duplicate_label_consistency()
    # visualize_duplicate_annotation_example()
    audit_duplicate_split_impact()