
import csv
import hashlib
import json
import random

from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq

from PIL import Image
from tqdm import tqdm


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PARQUET_DIR = (
    ROOT / "data" / "raw" / "tiny_genimage" / "data"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "tiny_genimage_v1"
)

SEED = 42

VALIDATION_FRACTION = 0.10

BATCH_SIZE = 64


# ==================================================
# LABEL MAPPINGS
# ==================================================

LABEL_NAMES = {
    0: "Original",
    1: "AI-generated"
}

GENERATOR_NAMES = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong"
}

IMAGE_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "GIF": ".gif",
    "TIFF": ".tif"
}

CSV_COLUMNS = [
    "image_path",
    "label",
    "class_name",
    "generator_id",
    "generator_name",
    "source_split",
    "split",
    "source_file",
    "sha256",
    "width",
    "height",
    "image_format"
]


# ==================================================
# IMAGE EXTRACTION
# ==================================================

def extract_file(
    parquet_path,
    source_split,
    progress,
    records,
    seen_hashes,
    conflicted_hashes,
    stats
):

    parquet_file = pq.ParquetFile(parquet_path)

    for batch in parquet_file.iter_batches(
        columns=["image", "label", "generator"],
        batch_size=BATCH_SIZE
    ):

        for row in batch.to_pylist():

            progress.update(1)
            stats["rows_seen"] += 1

            # ----------------------------------
            # Read image information
            # ----------------------------------

            image_info = row.get("image") or {}

            image_bytes = image_info.get("bytes")

            label = row.get("label")
            generator = row.get("generator")

            if not isinstance(image_bytes, bytes):
                stats["invalid_rows"] += 1
                continue

            if label not in LABEL_NAMES:
                stats["invalid_rows"] += 1
                continue

            if generator not in GENERATOR_NAMES:
                stats["invalid_rows"] += 1
                continue

            # Verify label-generator consistency

            if (
                (label == 0 and generator != 0)
                or
                (label == 1 and generator == 0)
            ):
                stats["invalid_rows"] += 1
                continue

            # ----------------------------------
            # Calculate SHA-256 hash
            # ----------------------------------

            image_hash = hashlib.sha256(
                image_bytes
            ).hexdigest()

            if image_hash in conflicted_hashes:
                stats["conflicted_rows_skipped"] += 1
                continue

            # ----------------------------------
            # Detect duplicate images
            # ----------------------------------

            if image_hash in seen_hashes:

                previous = seen_hashes[image_hash]

                if (
                    previous["label"] != label
                    or
                    previous["generator_id"] != generator
                ):

                    # Conflicting metadata:
                    # exclude all copies of this image.

                    previous["_exclude"] = True

                    previous_path = ROOT / previous["image_path"]

                    previous_path.unlink(missing_ok=True)

                    del seen_hashes[image_hash]

                    conflicted_hashes.add(image_hash)

                    stats["conflicting_duplicate_groups"] += 1

                else:

                    stats["duplicates_skipped"] += 1

                continue

            # ----------------------------------
            # Validate image
            # ----------------------------------

            try:

                with Image.open(BytesIO(image_bytes)) as image:

                    image_format: str | None = image.format

                    width, height = image.size

                    image.verify()

                # FIX: Ensure image format is a valid string.

                if not isinstance(image_format, str):

                    stats["unsupported_formats"] += 1
                    continue

                extension = IMAGE_EXTENSIONS.get(image_format)

                if extension is None:

                    stats["unsupported_formats"] += 1
                    continue

            except Exception:

                stats["corrupt_images"] += 1
                continue

            # ----------------------------------
            # Determine storage directory
            # ----------------------------------

            class_folder = (
                "original"
                if label == 0
                else "ai_generated"
            )

            generator_name = GENERATOR_NAMES[generator]

            generator_folder = generator_name.lower()

            image_folder = (
                OUTPUT_DIR
                / "images"
                / class_folder
                / generator_folder
            )

            image_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            image_filename = image_hash + extension

            image_path = image_folder / image_filename

            # Preserve original image bytes.
            # No resizing or recompression.

            image_path.write_bytes(image_bytes)

            relative_path = image_path.relative_to(
                ROOT
            ).as_posix()

            # ----------------------------------
            # Save image metadata
            # ----------------------------------

            record = {
                "image_path": relative_path,
                "label": label,
                "class_name": LABEL_NAMES[label],
                "generator_id": generator,
                "generator_name": generator_name,
                "source_split": source_split,
                "split": "",
                "source_file": parquet_path.name,
                "sha256": image_hash,
                "width": width,
                "height": height,
                "image_format": image_format
            }

            records.append(record)

            seen_hashes[image_hash] = record


# ==================================================
# CREATE REPRODUCIBLE DATA SPLITS
# ==================================================

def create_splits(records):

    rng = random.Random(SEED)

    groups = defaultdict(list)

    test_records = []

    for record in records:

        if record["source_split"] == "validation":

            record["split"] = "test"

            test_records.append(record)

        else:

            key = (
                record["label"],
                record["generator_id"]
            )

            groups[key].append(record)

    train_records = []
    validation_records = []

    for key in sorted(groups):

        group = groups[key]

        rng.shuffle(group)

        validation_count = round(
            len(group) * VALIDATION_FRACTION
        )

        if len(group) > 1:

            validation_count = max(
                1,
                validation_count
            )

        group_validation = group[:validation_count]

        group_train = group[validation_count:]

        for record in group_validation:
            record["split"] = "validation"

        for record in group_train:
            record["split"] = "train"

        validation_records.extend(group_validation)

        train_records.extend(group_train)

    return {
        "train": train_records,
        "validation": validation_records,
        "test": test_records
    }


# ==================================================
# SAVE CSV FILES
# ==================================================

def save_csv(records, file_path):

    with file_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        writer.writeheader()

        for record in records:

            writer.writerow({
                column: record[column]
                for column in CSV_COLUMNS
            })


# ==================================================
# GENERATE DATASET STATISTICS
# ==================================================

def get_distribution(records):

    class_counts = Counter(
        record["class_name"]
        for record in records
    )

    generator_counts = Counter(
        record["generator_name"]
        for record in records
    )

    return {
        "total_images": len(records),
        "classes": dict(class_counts),
        "generators": dict(generator_counts)
    }


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 60)
    print("TINY-GENIMAGE PREPARATION")
    print("=" * 60)

    if not PARQUET_DIR.exists():

        raise FileNotFoundError(
            f"Parquet directory not found: {PARQUET_DIR}"
        )

    train_files = sorted(
        PARQUET_DIR.glob("train-*.parquet")
    )

    validation_files = sorted(
        PARQUET_DIR.glob("validation-*.parquet")
    )

    if len(train_files) != 14 or len(validation_files) != 4:

        raise RuntimeError(
            "Expected 14 training and 4 validation files."
        )

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

        raise FileExistsError(
            f"Output directory already contains files: {OUTPUT_DIR}\n"
            "Do not overwrite an existing prepared dataset. "
            "Remove or rename this generated directory before "
            "running a fresh preparation."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    expected_rows = sum(
        pq.ParquetFile(file).metadata.num_rows
        for file in train_files + validation_files
    )

    records = []

    seen_hashes = {}

    conflicted_hashes = set()

    stats = {
        "rows_seen": 0,
        "invalid_rows": 0,
        "corrupt_images": 0,
        "unsupported_formats": 0,
        "duplicates_skipped": 0,
        "conflicting_duplicate_groups": 0,
        "conflicted_rows_skipped": 0
    }

    print(f"\nExpected source rows: {expected_rows}")

    print("\nExtracting validation files first...")
    print("This preserves test data if exact duplicates exist.")

    with tqdm(
        total=expected_rows,
        desc="Extracting images",
        unit="image"
    ) as progress:

        # Process validation first to protect test data.

        for file in validation_files:

            extract_file(
                file,
                "validation",
                progress,
                records,
                seen_hashes,
                conflicted_hashes,
                stats
            )

        # Process training files afterward.

        for file in train_files:

            extract_file(
                file,
                "train",
                progress,
                records,
                seen_hashes,
                conflicted_hashes,
                stats
            )

    # ----------------------------------
    # Remove conflicting duplicate records
    # ----------------------------------

    records = [
        record
        for record in records
        if not record.get("_exclude", False)
    ]

    # ----------------------------------
    # Generate dataset splits
    # ----------------------------------

    print("\nAssigning dataset splits...")

    splits = create_splits(records)

    # ----------------------------------
    # Save individual CSV manifests
    # ----------------------------------

    for split_name, split_records in splits.items():

        save_csv(
            split_records,
            OUTPUT_DIR / f"{split_name}.csv"
        )

    # ----------------------------------
    # Save combined manifest
    # ----------------------------------

    split_order = {
        "train": 0,
        "validation": 1,
        "test": 2
    }

    records.sort(
        key=lambda record: (
            split_order[record["split"]],
            record["label"],
            record["generator_id"],
            record["sha256"]
        )
    )

    save_csv(
        records,
        OUTPUT_DIR / "manifest.csv"
    )

    # ----------------------------------
    # Save dataset summary
    # ----------------------------------

    summary = {

        "dataset": "Tiny-GenImage",

        "source": "TheKernel01/Tiny-GenImage",

        "license": "CC BY-NC-SA 4.0",

        "seed": SEED,

        "validation_fraction": VALIDATION_FRACTION,

        "class_mapping": {
            "0": "Original",
            "1": "AI-generated"
        },

        "splits": {

            name: get_distribution(split_records)

            for name, split_records in splits.items()
        },

        "preparation_statistics": {

            **stats,

            "final_unique_images": len(records)
        }
    }

    summary_path = OUTPUT_DIR / "dataset_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ----------------------------------
    # Final report
    # ----------------------------------

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)

    for name, split_records in splits.items():

        print(f"\n{name.upper()}")

        distribution = get_distribution(
            split_records
        )

        print(
            f"Total images: {distribution['total_images']}"
        )

        print(
            f"Classes: {distribution['classes']}"
        )

        print(
            f"Generators: {distribution['generators']}"
        )

    print("\nPREPARATION STATISTICS")

    for key, value in stats.items():

        print(f"{key}: {value}")

    print(f"\nFinal unique images: {len(records)}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    print("  train.csv")
    print("  validation.csv")
    print("  test.csv")
    print("  manifest.csv")
    print("  dataset_summary.json")

    print("\nDataset is ready for model training.")


if __name__ == "__main__":
    main()
