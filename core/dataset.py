
import csv
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from config import (
    PROJECT_ROOT,
    DATASET_SPLITS,
    CLASS_TO_IDX,
    GENERATOR_ID_TO_NAME,
)


class TinyGenImageDataset(Dataset):
    """
    Shared PyTorch dataset loader for Tiny-GenImage.

    Supported splits:
        - train
        - validation
        - test

    Each sample returns:
        image: RGB image or transformed tensor
        label: Binary classification label
        generator_id: Original generator category ID
    """

    def __init__(
        self,
        split: str,
        transform: Callable | None = None,
    ) -> None:

        # --------------------------------------
        # Validate requested split
        # --------------------------------------

        if split not in DATASET_SPLITS:

            raise ValueError(
                f"Invalid dataset split: {split}. "
                f"Choose from {list(DATASET_SPLITS.keys())}."
            )

        self.split = split
        self.transform = transform

        self.csv_path = DATASET_SPLITS[split]

        # --------------------------------------
        # Verify CSV existence
        # --------------------------------------

        if not self.csv_path.is_file():

            raise FileNotFoundError(
                f"Dataset CSV not found: {self.csv_path}"
            )

        self.root = PROJECT_ROOT.resolve()

        # --------------------------------------
        # Load dataset records
        # --------------------------------------

        self.records = self._load_records()

        if not self.records:

            raise RuntimeError(
                f"No images found in the {split} dataset."
            )

        print(
            f"Loaded {len(self.records):,} images "
            f"from the {split} dataset."
        )

    # ==========================================
    # LOAD CSV RECORDS
    # ==========================================

    def _load_records(self) -> list[dict[str, Any]]:

        records = []

        required_columns = {
            "image_path",
            "label",
            "class_name",
            "generator_id",
            "generator_name",
            "split",
        }

        with self.csv_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:

                raise ValueError(
                    f"CSV has no header: {self.csv_path}"
                )

            missing_columns = (
                required_columns - set(reader.fieldnames)
            )

            if missing_columns:

                raise ValueError(
                    f"Missing CSV columns: {missing_columns}"
                )

            for row_number, row in enumerate(
                reader,
                start=2
            ):

                try:

                    # ----------------------------------
                    # Read and validate class information
                    # ----------------------------------

                    label = int(row["label"])

                    generator_id = int(
                        row["generator_id"]
                    )

                    class_name = row["class_name"]

                    expected_label = CLASS_TO_IDX.get(
                        class_name
                    )

                    if expected_label is None:

                        raise ValueError(
                            f"Unknown class: {class_name}"
                        )

                    if label != expected_label:

                        raise ValueError(
                            f"Class-label mismatch: {class_name}, {label}"
                        )

                    if (
                        generator_id
                        not in GENERATOR_ID_TO_NAME
                    ):

                        raise ValueError(
                            f"Unknown generator ID: {generator_id}"
                        )

                    expected_generator = (
                        GENERATOR_ID_TO_NAME[generator_id]
                    )

                    if row["generator_name"] != expected_generator:

                        raise ValueError(
                            "Generator ID and name do not match."
                        )

                    # Ensure class and generator are consistent.

                    if (
                        (label == 0 and generator_id != 0)
                        or
                        (label == 1 and generator_id == 0)
                    ):

                        raise ValueError(
                            "Invalid class-generator combination."
                        )

                    # ----------------------------------
                    # Validate dataset split
                    # ----------------------------------

                    if row["split"] != self.split:

                        raise ValueError(
                            f"Expected split {self.split}, "
                            f"received {row['split']}."
                        )

                    # ----------------------------------
                    # Resolve image path
                    # ----------------------------------

                    relative_path = Path(
                        row["image_path"]
                    )

                    if relative_path.is_absolute():

                        raise ValueError(
                            "Dataset image paths must be relative."
                        )

                    image_path = (
                        self.root / relative_path
                    ).resolve()

                    # Prevent paths outside project directory.

                    try:

                        image_path.relative_to(self.root)

                    except ValueError as error:

                        raise ValueError(
                            "Image path points outside project directory."
                        ) from error

                    # ----------------------------------
                    # Save validated record
                    # ----------------------------------

                    records.append(
                        {
                            "image_path": image_path,
                            "label": label,
                            "generator_id": generator_id,
                            "class_name": class_name,
                        }
                    )

                except (ValueError, TypeError, KeyError) as error:

                    raise ValueError(
                        f"Invalid dataset record at "
                        f"{self.csv_path.name}, "
                        f"row {row_number}: {error}"
                    ) from error

        return records

    # ==========================================
    # DATASET LENGTH
    # ==========================================

    def __len__(self) -> int:

        return len(self.records)

    # ==========================================
    # LOAD INDIVIDUAL IMAGE
    # ==========================================

    def __getitem__(self, index: int) -> dict[str, Any]:

        record = self.records[index]

        image_path = record["image_path"]

        # --------------------------------------
        # Verify image exists
        # --------------------------------------

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # --------------------------------------
        # Open image and convert to RGB
        # --------------------------------------

        try:

            with Image.open(image_path) as source_image:

                image = source_image.convert("RGB")

        except Exception as error:

            raise RuntimeError(
                f"Could not load image: {image_path}"
            ) from error

        # --------------------------------------
        # Apply model-specific transformations
        # --------------------------------------

        if self.transform is not None:

            image = self.transform(image)

        # --------------------------------------
        # Return standardized sample
        # --------------------------------------

        return {
            "image": image,
            "label": record["label"],
            "generator_id": record["generator_id"],
        }
