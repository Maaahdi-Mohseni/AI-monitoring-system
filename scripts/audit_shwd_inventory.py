from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "shwd"

IMAGE_DIR = DATASET_ROOT / "JPEGImages"
ANNOTATION_DIR = DATASET_ROOT / "Annotations"
IMAGESETS_DIR = DATASET_ROOT / "ImageSets" / "Main"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_file_stems(directory: Path, extensions: set[str]) -> set[str]:
    return {
        file.stem
        for file in directory.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    }


def main():
    print("SHWD DATASET INVENTORY")
    print("=" * 40)

    images = get_file_stems(IMAGE_DIR, IMAGE_EXTENSIONS)
    annotations = get_file_stems(ANNOTATION_DIR, {".xml"})

    print(f"\nTotal images: {len(images)}")
    print(f"Total XML annotations: {len(annotations)}")

    print("\nImage-Annotation matching:")
    print(f"Images without XML: {len(images - annotations)}")
    print(f"XML without image: {len(annotations - images)}")

    print("\nImageSets/Main files:")

    split_members = {}

    split_files = sorted(
        file for file in IMAGESETS_DIR.iterdir()
        if file.is_file() and file.suffix.lower() == ".txt"
    )

    for split_file in split_files:
        members = {
            line.strip().split()[0]
            for line in split_file.read_text().splitlines()
            if line.strip()
        }

        split_members[split_file.stem] = members

        print(f"\n{split_file.name}")
        print(f"  Listed images: {len(members)}")
        print(f"  Missing images: {len(members - images)}")
        print(f"  Missing XML: {len(members - annotations)}")

    print("\nSPLIT VALIDATION")
    print("=" * 40)

    required_splits = {"train", "val", "trainval", "test"}

    if not required_splits.issubset(split_members):
        print("ERROR: Required split files are missing.")
        return

    train = split_members["train"]
    val = split_members["val"]
    trainval = split_members["trainval"]
    test = split_members["test"]

    train_val_overlap = train & val
    trainval_test_overlap = trainval & test
    uncovered_images = images - (trainval | test)
    unknown_images = (trainval | test) - images

    checks = {
        "Train / Val overlap": len(train_val_overlap) == 0,
        "Trainval / Test overlap": len(trainval_test_overlap) == 0,
        "All images covered": len(uncovered_images) == 0,
        "No unknown images": len(unknown_images) == 0,
        "Trainval equals Train + Val": trainval == (train | val),
    }

    print(f"\nTrain / Val overlap: {len(train_val_overlap)}")
    print(f"Trainval / Test overlap: {len(trainval_test_overlap)}")
    print(f"Uncovered images: {len(uncovered_images)}")
    print(f"Unknown images: {len(unknown_images)}")

    print("\nValidation results:")

    for check_name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{check_name}: {status}")

    print("\nInventory completed.")


if __name__ == "__main__":
    main()