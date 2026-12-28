
from pathlib import Path, PureWindowsPath
from collections import Counter
import xml.etree.ElementTree as ET


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "shwd"

ANNOTATIONS_DIR = DATASET_ROOT / "Annotations"
IMAGES_DIR = DATASET_ROOT / "JPEGImages"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ============================================================
# Helper functions
# ============================================================

def get_xml_files():
    """Return all XML annotation files."""
    return sorted(ANNOTATIONS_DIR.glob("*.xml"))


def get_image_files():
    """Return all supported image files."""
    return sorted(
        path
        for path in IMAGES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def normalize_filename(filename):
    """
    Normalize filenames from both Windows and Unix paths.
    Return only the lowercase filename.
    """

    filename = filename.strip().replace("\\", "/")
    return PureWindowsPath(filename).name.lower()


# ============================================================
# 1. XML Parsing Audit
# ============================================================

def audit_xml_parsing():
    """Check whether all XML annotation files can be parsed."""

    xml_files = get_xml_files()

    valid_count = 0
    invalid_files = []

    for xml_file in xml_files:
        try:
            ET.parse(xml_file)
            valid_count += 1

        except (ET.ParseError, OSError):
            invalid_files.append(xml_file.name)

    print("\nSHWD XML Parsing Audit")
    print("-" * 40)

    print(f"Total XML files: {len(xml_files)}")
    print(f"Valid XML files: {valid_count}")
    print(f"Invalid XML files: {len(invalid_files)}")

    if invalid_files:
        print("\nInvalid files:")

        for filename in invalid_files:
            print(f"- {filename}")


# ============================================================
# 2. Required Fields Audit
# ============================================================

def audit_required_fields():
    """Check required fields in SHWD XML annotations."""

    xml_files = get_xml_files()

    missing_fields = []
    total_objects = 0

    for xml_file in xml_files:

        try:
            root = ET.parse(xml_file).getroot()

        except (ET.ParseError, OSError):
            continue

        # Check filename
        if not root.findtext("filename"):
            missing_fields.append(
                f"{xml_file.name}: missing filename"
            )

        # Check image size
        size = root.find("size")

        if size is None:
            missing_fields.append(
                f"{xml_file.name}: missing size"
            )

        else:
            width = size.findtext("width")
            height = size.findtext("height")
            depth = size.findtext("depth")

            if not width:
                missing_fields.append(
                    f"{xml_file.name}: missing width"
                )

            if not height:
                missing_fields.append(
                    f"{xml_file.name}: missing height"
                )

            if not depth:
                missing_fields.append(
                    f"{xml_file.name}: missing depth"
                )

        # Check objects
        objects = root.findall("object")

        if not objects:
            missing_fields.append(
                f"{xml_file.name}: no object found"
            )

        for obj_index, obj in enumerate(objects, start=1):

            total_objects += 1

            if not obj.findtext("name"):
                missing_fields.append(
                    f"{xml_file.name}: object {obj_index} missing name"
                )

            if obj.find("bndbox") is None:
                missing_fields.append(
                    f"{xml_file.name}: object {obj_index} missing bndbox"
                )

    print("\nSHWD Required Fields Audit")
    print("-" * 40)

    print(f"Total XML files: {len(xml_files)}")
    print(f"Total objects: {total_objects}")
    print(f"Missing field issues: {len(missing_fields)}")

    if missing_fields:
        print("\nIssues:")

        for issue in missing_fields:
            print(f"- {issue}")


# ============================================================
# 3. Image Matching Audit
# ============================================================


def audit_image_matching():
    """
    Match XML annotations with actual image files.

    Matching priority:
    1. Exact filename match.
    2. XML filename without extension.
    3. XML annotation filename stem as fallback.
    """

    xml_files = get_xml_files()
    image_files = get_image_files()

    # Build image lookup dictionaries
    image_lookup = {
        image.name.lower(): image
        for image in image_files
    }

    image_stem_lookup = {}

    for image in image_files:
        image_stem_lookup.setdefault(
            image.stem.lower(), []
        ).append(image)

    exact_matches = []
    fallback_matches = []
    missing_images = []
    ambiguous_matches = []
    duplicate_references = []

    reference_counter = Counter()

    for xml_file in xml_files:

        try:
            root = ET.parse(xml_file).getroot()

        except (ET.ParseError, OSError):
            continue

        xml_filename = root.findtext("filename")

        if not xml_filename:
            missing_images.append(
                f"{xml_file.name}: missing XML filename"
            )
            continue

        # Normalize Windows / Unix filename
        normalized_name = normalize_filename(xml_filename)

        # Count references
        reference_counter[normalized_name] += 1

        # Method 1: Exact filename matching
        if normalized_name in image_lookup:

            exact_matches.append(
                (xml_file.name, image_lookup[normalized_name].name)
            )

            continue

        # Method 2: Match using XML filename stem
        xml_stem = Path(normalized_name).stem.lower()

        stem_candidates = image_stem_lookup.get(xml_stem, [])

        if len(stem_candidates) == 1:

            fallback_matches.append(
                (xml_file.name, stem_candidates[0].name)
            )

            continue

        if len(stem_candidates) > 1:

            ambiguous_matches.append(
                f"{xml_file.name}: multiple images for {xml_stem}"
            )

            continue

        # Method 3: Match using annotation XML stem
        annotation_stem = xml_file.stem.lower()

        annotation_candidates = image_stem_lookup.get(
            annotation_stem, []
        )

        if len(annotation_candidates) == 1:

            fallback_matches.append(
                (xml_file.name, annotation_candidates[0].name)
            )

            continue

        if len(annotation_candidates) > 1:

            ambiguous_matches.append(
                f"{xml_file.name}: multiple annotation-stem candidates"
            )

            continue

        # No matching image found
        missing_images.append(
            f"{xml_file.name}: {normalized_name}"
        )

    # Find repeated XML filename references
    for filename, count in reference_counter.items():

        if count > 1:
            duplicate_references.append(
                f"{filename}: referenced {count} times"
            )

    # Print audit report
    print("\nSHWD Image Matching Audit")
    print("-" * 40)

    print(f"Total XML files: {len(xml_files)}")
    print(f"Total image files: {len(image_files)}")

    print(f"Exact matches: {len(exact_matches)}")
    print(f"Fallback matches: {len(fallback_matches)}")
    print(f"Missing images: {len(missing_images)}")
    print(f"Ambiguous matches: {len(ambiguous_matches)}")
    print(f"Duplicate references: {len(duplicate_references)}")

    # Show only problematic cases (maximum 20 each)

    if missing_images:
        print("\nMissing images (first 20):")

        for issue in missing_images[:20]:
            print(f"- {issue}")

    if ambiguous_matches:
        print("\nAmbiguous matches (first 20):")

        for issue in ambiguous_matches[:20]:
            print(f"- {issue}")

    if duplicate_references:
        print("\nDuplicate references (first 20):")

        for issue in duplicate_references[:20]:
            print(f"- {issue}")
            
            
            

def audit_class_distribution():
    """
    Analyze class distribution in SHWD annotations.
    """

    xml_files = get_xml_files()

    class_counter = Counter()
    unknown_classes = []

    allowed_classes = {"hat", "person"}

    for xml_file in xml_files:

        try:
            root = ET.parse(xml_file).getroot()

        except (ET.ParseError, OSError):
            continue

        for obj in root.findall("object"):

            class_name = obj.findtext("name")

            if not class_name:
                continue

            class_name = class_name.strip().lower()

            class_counter[class_name] += 1

            if class_name not in allowed_classes:
                unknown_classes.append(
                    f"{xml_file.name}: {class_name}"
                )

    print("\nSHWD Class Distribution Audit")
    print("-" * 40)

    print(f"Total XML files: {len(xml_files)}")
    print(f"Total annotated objects: {sum(class_counter.values())}")

    print("\nClass counts:")

    for class_name, count in sorted(class_counter.items()):
        print(f"{class_name}: {count}")

    print(f"\nUnknown classes: {len(unknown_classes)}")

    if unknown_classes:
        print("\nUnknown class examples (first 20):")

        for issue in unknown_classes[:20]:
            print(f"- {issue}")





def audit_bounding_boxes():
    """
    Check bounding box validity in SHWD annotations.
    """

    xml_files = get_xml_files()

    total_boxes = 0
    invalid_boxes = []
    out_of_bounds = []

    for xml_file in xml_files:

        try:
            root = ET.parse(xml_file).getroot()

        except (ET.ParseError, OSError):
            continue

        width = int(root.findtext("size/width"))
        height = int(root.findtext("size/height"))

        for obj in root.findall("object"):

            class_name = obj.findtext("name", default="unknown")

            box = obj.find("bndbox")

            if box is None:
                continue

            total_boxes += 1

            xmin = int(box.findtext("xmin"))
            ymin = int(box.findtext("ymin"))
            xmax = int(box.findtext("xmax"))
            ymax = int(box.findtext("ymax"))

            if xmin >= xmax or ymin >= ymax:
                invalid_boxes.append(
                    f"{xml_file.name}: invalid box for {class_name}"
                )
                continue

            if (
                xmin < 0 or ymin < 0
                or xmax > width or ymax > height
            ):
                out_of_bounds.append(
                    f"{xml_file.name}: box outside image for {class_name}"
                )

    print("\nSHWD Bounding Box Audit")
    print("-" * 40)

    print(f"Total bounding boxes: {total_boxes}")
    print(f"Invalid boxes: {len(invalid_boxes)}")
    print(f"Out-of-bounds boxes: {len(out_of_bounds)}")

    for issue in invalid_boxes[:20]:
        print(f"- {issue}")

    for issue in out_of_bounds[:20]:
        print(f"- {issue}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("MAIN STARTED")

    audit_xml_parsing()
    audit_required_fields()
    audit_image_matching()
    audit_class_distribution()
    audit_bounding_boxes()