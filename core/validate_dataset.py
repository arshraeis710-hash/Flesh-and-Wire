
import csv
import hashlib

from collections import Counter, defaultdict
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "data" / "processed" / "tiny_genimage_v1"
)

SPLITS = ["train", "validation", "test"]

CLASS_NAMES = {
    "0": "Original",
    "1": "AI-generated"
}


# ==========================================
# READ CSV
# ==========================================

def read_csv(file_path):

    with file_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


# ==========================================
# CALCULATE FILE HASH
# ==========================================

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ==========================================
# VALIDATE DATASET
# ==========================================

def main():

    print("=" * 60)
    print("PREPARED DATASET VALIDATION")
    print("=" * 60)

    errors = []

    manifest_path = DATA_DIR / "manifest.csv"

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    records = read_csv(manifest_path)

    if not records:

        raise RuntimeError("Manifest is empty.")

    required_columns = {
        "image_path",
        "label",
        "class_name",
        "generator_id",
        "generator_name",
        "source_split",
        "split",
        "sha256"
    }

    if not required_columns.issubset(records[0].keys()):

        raise RuntimeError(
            "Manifest is missing required columns."
        )

    print(f"\nManifest entries: {len(records)}")

    seen_hashes = set()

    split_records = defaultdict(list)

    class_counts = defaultdict(Counter)

    missing_files = 0
    hash_errors = 0
    duplicate_hashes = 0
    invalid_labels = 0

    # ======================================
    # CHECK EACH MANIFEST ENTRY
    # ======================================

    print("\nChecking image files and hashes...")

    for index, record in enumerate(records, start=1):

        if index % 5000 == 0:

            print(f"Checked {index}/{len(records)} images")

        relative_path = Path(record["image_path"])

        image_path = (
            ROOT / relative_path
        ).resolve()

        # Check path remains inside project directory

        try:

            image_path.relative_to(ROOT.resolve())

        except ValueError:

            errors.append(
                f"Invalid image path: {record['image_path']}"
            )

            continue

        # Check file exists

        if not image_path.is_file():

            missing_files += 1
            continue

        # Check class mapping

        label = record["label"]

        if (
            label not in CLASS_NAMES
            or record["class_name"] != CLASS_NAMES[label]
        ):

            invalid_labels += 1
            continue

        # Check generator consistency

        try:

            generator_id = int(record["generator_id"])

        except ValueError:

            invalid_labels += 1
            continue

        if (
            (label == "0" and generator_id != 0)
            or
            (label == "1" and generator_id == 0)
        ):

            invalid_labels += 1
            continue

        # Check split and source consistency

        split = record["split"]
        source_split = record["source_split"]

        if (
            split not in SPLITS
            or
            (
                split == "test"
                and source_split != "validation"
            )
            or
            (
                split in ("train", "validation")
                and source_split != "train"
            )
        ):

            errors.append(
                f"Invalid split assignment: {record['image_path']}"
            )

        # Check duplicate hashes

        expected_hash = record["sha256"]

        if expected_hash in seen_hashes:

            duplicate_hashes += 1

        seen_hashes.add(expected_hash)

        # Verify actual file hash

        actual_hash = calculate_hash(image_path)

        if actual_hash != expected_hash:

            hash_errors += 1
            continue

        split_records[split].append(record)

        class_counts[split][record["class_name"]] += 1

    # ======================================
    # CHECK INDIVIDUAL CSV FILES
    # ======================================

    print("\nChecking individual split manifests...")

    for split in SPLITS:

        split_path = DATA_DIR / f"{split}.csv"

        if not split_path.exists():

            errors.append(
                f"Missing split CSV: {split_path.name}"
            )

            continue

        split_csv_records = read_csv(split_path)

        manifest_hashes = Counter(
            r["sha256"]
            for r in split_records[split]
        )

        csv_hashes = Counter(
            r["sha256"]
            for r in split_csv_records
        )

        if manifest_hashes != csv_hashes:

            errors.append(
                f"{split}.csv does not match manifest.csv"
            )

    # ======================================
    # PRINT RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)

    for split in SPLITS:

        print(f"\n{split.upper()}")

        print(
            f"Total images: {len(split_records[split])}"
        )

        for class_name in CLASS_NAMES.values():

            print(
                f"{class_name}: "
                f"{class_counts[split][class_name]}"
            )

    print("\nFILE INTEGRITY")

    print(f"Missing files: {missing_files}")
    print(f"Hash mismatches: {hash_errors}")
    print(f"Duplicate hashes: {duplicate_hashes}")
    print(f"Invalid labels: {invalid_labels}")
    print(f"Other errors: {len(errors)}")

    if errors:

        for error in errors[:20]:

            print("ERROR:", error)

    # ======================================
    # FINAL STATUS
    # ======================================

    if (
        missing_files == 0
        and hash_errors == 0
        and duplicate_hashes == 0
        and invalid_labels == 0
        and len(errors) == 0
    ):

        print("\nDATASET VALIDATION PASSED")

        print("All manifests and image files are consistent.")

    else:

        print("\nDATASET VALIDATION FAILED")

        raise RuntimeError(
            "Please resolve the reported dataset errors."
        )


if __name__ == "__main__":

    main()
