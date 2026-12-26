
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Active dataset configuration
# DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "hard-hat-workers"

# DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "construction-ppe"


SPLITS = {
    "train": ("train/images", "train/labels"),
    "valid": ("valid/images", "valid/labels"),
}

# SPLITS = {
#     "train": ("images/train", "labels/train"),
#     "val": ("images/val", "labels/val"),
# }

# SPLITS = {
#     "train": ("train/images", "train/labels"),
#     "valid": ("valid/images", "valid/labels"),
#     "test": ("test/images", "test/labels"),
# }


def scan_dataset(dataset_root: Path, splits: dict[str, tuple[str, str]]):
    """
    Scan dataset splits and identify missing images
    or annotation files.
    """

    results = {}

    for split, (image_path, label_path) in splits.items():

        image_dir = dataset_root / image_path
        label_dir = dataset_root / label_path

        # Find all image files
        image_files = {
            path.stem
            for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }

        # Find all annotation files
        label_files = {
            path.stem
            for path in label_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".txt"
        }

        # Compare image and annotation names
        missing_labels = image_files - label_files
        orphan_labels = label_files - image_files

        results[split] = {
            "image_count": len(image_files),
            "label_count": len(label_files),
            "missing_labels": sorted(missing_labels),
            "orphan_labels": sorted(orphan_labels),
        }

    return results


if __name__ == "__main__":

    audit_results = scan_dataset(DATASET_ROOT, SPLITS)

    for split, result in audit_results.items():
        print(f"\n--- {split.upper()} ---")
        print(f"Images: {result['image_count']}")
        print(f"Labels: {result['label_count']}")
        print(f"Missing labels: {len(result['missing_labels'])}")
        print(f"Orphan labels: {len(result['orphan_labels'])}")

        if result["missing_labels"]:
            print("Missing:", result["missing_labels"])

        if result["orphan_labels"]:
            print("Orphan:", result["orphan_labels"])
