
from collections import Counter
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PARQUET_DIR = ROOT / "data" / "raw" / "tiny_genimage" / "data"


# --------------------------------------------------
# LABEL MAPPINGS
# --------------------------------------------------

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


# --------------------------------------------------
# INSPECT DATASET
# --------------------------------------------------

def inspect_split(split_name, files):

    label_counts = Counter()
    generator_counts = Counter()
    combination_counts = Counter()

    total_rows = 0
    missing_values = 0

    print(f"\n{'=' * 55}")
    print(f"INSPECTING: {split_name.upper()}")
    print(f"{'=' * 55}")

    for file in files:

        parquet_file = pq.ParquetFile(file)

        total_rows += parquet_file.metadata.num_rows

        for batch in parquet_file.iter_batches(
            columns=["label", "generator"],
            batch_size=8192
        ):

            labels = batch.column("label").to_pylist()
            generators = batch.column("generator").to_pylist()

            for label, generator in zip(labels, generators):

                if label is None or generator is None:
                    missing_values += 1
                    continue

                label_counts[label] += 1
                generator_counts[generator] += 1
                combination_counts[(label, generator)] += 1

    print(f"\nParquet files: {len(files)}")
    print(f"Total images: {total_rows}")
    print(f"Missing labels/generators: {missing_values}")

    print("\nBINARY CLASS DISTRIBUTION")

    for label, count in sorted(label_counts.items()):

        name = LABEL_NAMES.get(label, "UNKNOWN")

        print(f"{name} ({label}): {count}")

    print("\nGENERATOR DISTRIBUTION")

    for generator, count in sorted(generator_counts.items()):

        name = GENERATOR_NAMES.get(generator, "UNKNOWN")

        print(f"{name} ({generator}): {count}")

    print("\nCLASS BY GENERATOR")

    for (label, generator), count in sorted(
        combination_counts.items()
    ):

        label_name = LABEL_NAMES.get(label, "UNKNOWN")
        generator_name = GENERATOR_NAMES.get(
            generator, "UNKNOWN"
        )

        print(
            f"{label_name} | {generator_name}: {count}"
        )

    return total_rows, label_counts, generator_counts


# --------------------------------------------------
# INSPECT ONE ACTUAL IMAGE
# --------------------------------------------------

def inspect_sample_image(train_files):

    print(f"\n{'=' * 55}")
    print("SAMPLE IMAGE INSPECTION")
    print(f"{'=' * 55}")

    parquet_file = pq.ParquetFile(train_files[0])

    table = parquet_file.read_row_group(
        0,
        columns=["image"]
    )

    image_record = table.column("image")[0].as_py()

    if image_record is None:
        print("ERROR: Sample image record is empty.")
        return

    image_bytes = image_record.get("bytes")
    image_path = image_record.get("path")

    print(f"Stored image path: {image_path}")
    if image_bytes is None:
        print("ERROR: Image bytes are missing.")
        return

    print(f"Image byte size: {len(image_bytes):,}")

    try:

        with Image.open(BytesIO(image_bytes)) as image:

            print(f"Image format: {image.format}")
            print(f"Image dimensions: {image.size}")

            image.verify()

        print("Image integrity: VALID")

    except Exception as error:

        print(f"Image integrity: FAILED")
        print(f"Error: {error}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not PARQUET_DIR.exists():

        raise FileNotFoundError(
            f"Dataset directory not found: {PARQUET_DIR}"
        )

    train_files = sorted(
        PARQUET_DIR.glob("train-*.parquet")
    )

    validation_files = sorted(
        PARQUET_DIR.glob("validation-*.parquet")
    )

    print("=" * 55)
    print("TINY-GENIMAGE DATASET INSPECTION")
    print("=" * 55)

    print(f"\nTraining shards: {len(train_files)}")
    print(f"Validation shards: {len(validation_files)}")

    if len(train_files) != 14 or len(validation_files) != 4:

        raise RuntimeError(
            "Unexpected number of Parquet files. "
            "Expected 14 training and 4 validation files."
        )

    train_rows, train_labels, _ = inspect_split(
        "Training", train_files
    )

    validation_rows, validation_labels, _ = inspect_split(
        "Validation", validation_files
    )

    print(f"\n{'=' * 55}")
    print("TOTAL DATASET SUMMARY")
    print(f"{'=' * 55}")

    print(f"Total images: {train_rows + validation_rows}")

    for label in sorted(LABEL_NAMES):

        count = (
            train_labels[label]
            + validation_labels[label]
        )

        print(f"{LABEL_NAMES[label]}: {count}")

    inspect_sample_image(train_files)

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
