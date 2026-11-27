
import argparse
import importlib
import json
import random
import time

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from core.dataset import TinyGenImageDataset

from config import (
    CLASS_TO_IDX,
    RANDOM_SEED,
    MODEL_WEIGHT_PATHS,
    MODEL_REPORT_DIRS,
    GENERATOR_ID_TO_NAME,
)


# ==================================================
# 1. EVALUATION CONFIGURATION
# ==================================================

MODEL_BATCH_SIZES = {
    "vit": 4,
    "efficientnet": 16
}

NUM_CLASSES = 2

CLASS_NAMES = {
    0: "Original",
    1: "AI-generated"
}


# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducible evaluation."""

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 3. DEVICE SELECTION
# ==================================================

def get_device() -> torch.device:
    """Select GPU if available, otherwise CPU."""

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(
            "\nGPU detected:",
            torch.cuda.get_device_name(0)
        )

    else:

        device = torch.device("cpu")

        print("\nCUDA unavailable. Using CPU.")

    return device


# ==================================================
# 4. LOAD TRAINED MODEL
# ==================================================

def load_trained_model(
    model_name: str,
    device: torch.device
):
    """
    Load the selected architecture and its trained checkpoint.

    Expected model interface:

        build_model(pretrained=True/False)
        get_transforms(model)
        get_model_info()
    """

    if model_name not in MODEL_BATCH_SIZES:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    checkpoint_path = MODEL_WEIGHT_PATHS[model_name]

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Trained checkpoint not found: {checkpoint_path}"
        )

    module = importlib.import_module(
        f"models.{model_name}"
    )

    # Build architecture without downloading pretrained
    # weights again. The trained checkpoint supplies them.

    model = module.build_model(
        pretrained=False
    )

    # Load checkpoint safely onto CPU first.

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint.get("model_name") != model_name:

        raise ValueError(
            "Checkpoint model name does not match "
            "the requested architecture."
        )

    if checkpoint.get("class_to_idx") != CLASS_TO_IDX:

        raise ValueError(
            "Checkpoint class mapping does not match "
            "the current project configuration."
        )

    state_dict = checkpoint.get("model_state_dict")

    if not isinstance(state_dict, dict):

        raise ValueError(
            "Invalid model state dictionary."
        )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)

    model.eval()

    transforms_dict = module.get_transforms(model)

    model_info = checkpoint.get(
        "model_info",
        module.get_model_info()
    )

    return model, transforms_dict, model_info, checkpoint


# ==================================================
# 5. CALCULATE ROC-AUC
# ==================================================

def calculate_roc_auc(
    labels: torch.Tensor,
    scores: torch.Tensor
) -> float | None:

    """
    Calculate binary ROC-AUC using the
    rank-based Mann-Whitney U formulation.

    This avoids requiring an additional
    scikit-learn dependency.
    """

    labels = labels.detach().cpu().long()

    scores = scores.detach().cpu().double()

    positive_count = int(
        (labels == 1).sum().item()
    )

    negative_count = int(
        (labels == 0).sum().item()
    )

    if positive_count == 0 or negative_count == 0:

        return None

    sorted_scores, indices = torch.sort(scores)

    sorted_labels = labels[indices].double()

    unique_scores, inverse, counts = torch.unique_consecutive(
        sorted_scores,
        return_inverse=True,
        return_counts=True
    )

    del unique_scores

    # Calculate average ranks for tied prediction scores.

    counts_float = counts.double()

    ending_ranks = torch.cumsum(counts_float, dim=0)

    starting_ranks = ending_ranks - counts_float + 1

    average_ranks = (
        starting_ranks + ending_ranks
    ) / 2.0

    positives_per_group = torch.zeros(
        len(counts),
        dtype=torch.float64
    )

    positives_per_group.scatter_add_(
        0,
        inverse,
        sorted_labels
    )

    positive_rank_sum = (
        positives_per_group * average_ranks
    ).sum().item()

    auc = (
        positive_rank_sum
        - positive_count * (positive_count + 1) / 2
    ) / (
        positive_count * negative_count
    )

    return float(auc)


# ==================================================
# 6. SAFE DIVISION
# ==================================================

def safe_divide(
    numerator: float,
    denominator: float
) -> float:

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ==================================================
# 7. CALCULATE CLASSIFICATION METRICS
# ==================================================

def calculate_classification_metrics(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    probabilities: torch.Tensor
) -> dict[str, Any]:

    """
    Calculate classification metrics.

    Confusion matrix layout:

        [[TN, FP],
         [FN, TP]]
    """

    labels = labels.detach().cpu().long()

    predictions = predictions.detach().cpu().long()

    probabilities = probabilities.detach().cpu().float()

    matrix = torch.bincount(
        labels * NUM_CLASSES + predictions,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    tn, fp, fn, tp = matrix.flatten().tolist()

    total = tn + fp + fn + tp

    # ----------------------------------------------
    # Overall accuracy
    # ----------------------------------------------

    accuracy = safe_divide(
        tn + tp,
        total
    )

    # ----------------------------------------------
    # Original class metrics
    # ----------------------------------------------

    original_precision = safe_divide(
        tn,
        tn + fn
    )

    original_recall = safe_divide(
        tn,
        tn + fp
    )

    original_f1 = safe_divide(
        2 * original_precision * original_recall,
        original_precision + original_recall
    )

    # ----------------------------------------------
    # AI-generated class metrics
    # ----------------------------------------------

    ai_precision = safe_divide(
        tp,
        tp + fp
    )

    ai_recall = safe_divide(
        tp,
        tp + fn
    )

    ai_f1 = safe_divide(
        2 * ai_precision * ai_recall,
        ai_precision + ai_recall
    )

    # ----------------------------------------------
    # Macro and weighted averages
    # ----------------------------------------------

    macro_precision = (
        original_precision + ai_precision
    ) / 2

    macro_recall = (
        original_recall + ai_recall
    ) / 2

    macro_f1 = (
        original_f1 + ai_f1
    ) / 2

    original_support = tn + fp

    ai_support = tp + fn

    weighted_f1 = safe_divide(
        original_f1 * original_support
        + ai_f1 * ai_support,
        total
    )

    balanced_accuracy = (
        original_recall + ai_recall
    ) / 2

    # ----------------------------------------------
    # ROC-AUC
    # ----------------------------------------------

    roc_auc = calculate_roc_auc(
        labels,
        probabilities
    )

    return {

        "accuracy": accuracy,

        "precision": ai_precision,

        "recall": ai_recall,

        "f1_score": ai_f1,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1_score": macro_f1,

        "weighted_f1_score": weighted_f1,

        "balanced_accuracy": balanced_accuracy,

        "roc_auc": roc_auc,

        "confusion_matrix": [
            [tn, fp],
            [fn, tp]
        ],

        "per_class": {

            "Original": {

                "precision": original_precision,

                "recall": original_recall,

                "f1_score": original_f1,

                "support": original_support

            },

            "AI-generated": {

                "precision": ai_precision,

                "recall": ai_recall,

                "f1_score": ai_f1,

                "support": ai_support

            }

        }

    }


# ==================================================
# 8. GENERATOR-WISE PERFORMANCE
# ==================================================

def calculate_generator_metrics(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    generator_ids: torch.Tensor
) -> dict[str, Any]:

    """
    Calculate model performance separately for
    each generator category.

    Real images:
        Measures original-image recognition rate.

    AI-generated images:
        Measures AI detection rate per generator.
    """

    labels = labels.detach().cpu()

    predictions = predictions.detach().cpu()

    generator_ids = generator_ids.detach().cpu()

    results = {}

    for generator_id in torch.unique(generator_ids).tolist():

        mask = generator_ids == generator_id

        group_labels = labels[mask]

        group_predictions = predictions[mask]

        count = len(group_labels)

        correct = int(
            (group_labels == group_predictions).sum().item()
        )

        accuracy = safe_divide(
            correct,
            count
        )

        generator_name = GENERATOR_ID_TO_NAME.get(
            generator_id,
            "Unknown"
        )

        item = {

            "generator_id": generator_id,

            "total_images": count,

            "accuracy": accuracy

        }

        if generator_id == 0:

            true_original = int(
                (group_predictions == 0).sum().item()
            )

            item["original_detection_rate"] = safe_divide(
                true_original,
                count
            )

            item["false_ai_detection_rate"] = safe_divide(
                count - true_original,
                count
            )

        else:

            detected_ai = int(
                (group_predictions == 1).sum().item()
            )

            item["ai_detection_rate"] = safe_divide(
                detected_ai,
                count
            )

            item["missed_ai_rate"] = safe_divide(
                count - detected_ai,
                count
            )

        results[generator_name] = item

    return results


# ==================================================
# 9. SAVE JSON REPORT
# ==================================================

def save_json(
    data: dict,
    output_path: Path
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = output_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(
        output_path
    )


# ==================================================
# 10. MAIN EVALUATION FUNCTION
# ==================================================

def evaluate_model(
    model_name: str,
    batch_size: int | None = None,
    num_workers: int = 0,
    use_amp: bool = True
) -> dict[str, Any]:

    """
    Evaluate a trained model using the untouched
    test dataset.

    This function never performs model training.
    """

    set_seed()

    device = get_device()

    # ----------------------------------------------
    # Determine batch size
    # ----------------------------------------------

    if batch_size is None:

        batch_size = MODEL_BATCH_SIZES[model_name]

    if batch_size < 1:

        raise ValueError(
            "Batch size must be at least 1."
        )

    if num_workers < 0:

        raise ValueError(
            "Number of workers cannot be negative."
        )

    amp_enabled = (
        device.type == "cuda" and use_amp
    )

    # ----------------------------------------------
    # Load trained model
    # ----------------------------------------------

    print("\nLoading trained model...")

    model, transforms_dict, model_info, checkpoint = (
        load_trained_model(
            model_name,
            device
        )
    )

    print("Model:", model_name)

    print("Model information:", model_info)

    print(
        "Best training epoch:",
        checkpoint.get("best_epoch")
    )

    # ----------------------------------------------
    # Load test dataset
    # ----------------------------------------------

    print("\nLoading untouched test dataset...")

    test_dataset = TinyGenImageDataset(
        split="test",
        transform=transforms_dict["test"]
    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=(device.type == "cuda"),

        drop_last=False

    )

    # ----------------------------------------------
    # Initialize metric storage
    # ----------------------------------------------

    all_labels = []

    all_predictions = []

    all_probabilities = []

    all_generator_ids = []

    total_inference_seconds = 0.0

    total_evaluation_start = time.perf_counter()

    if device.type == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)

    # ----------------------------------------------
    # Evaluation loop
    # ----------------------------------------------

    print("\nStarting test evaluation...")

    model.eval()

    progress = tqdm(
        test_loader,
        desc=f"Evaluating {model_name}",
        unit="batch"
    )

    with torch.inference_mode():

        for batch in progress:

            if device.type == "cuda":

                torch.cuda.synchronize()

            inference_start = time.perf_counter()

            images = batch["image"].to(
                device,
                non_blocking=True
            )

            labels = batch["label"].to(
                device,
                non_blocking=True,
                dtype=torch.long
            )

            generator_ids = batch["generator_id"]

            # --------------------------------------
            # Forward pass
            # --------------------------------------

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                logits = model(images)

            # --------------------------------------
            # Validate model output
            # --------------------------------------

            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:

                raise RuntimeError(
                    "Model returned an invalid output shape: "
                    f"{tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all():

                raise RuntimeError(
                    "Model returned non-finite predictions."
                )

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            if device.type == "cuda":

                torch.cuda.synchronize()

            inference_duration = (
                time.perf_counter() - inference_start
            )

            total_inference_seconds += inference_duration

            # --------------------------------------
            # Store predictions
            # --------------------------------------

            all_labels.append(
                labels.cpu()
            )

            all_predictions.append(
                predictions.cpu()
            )

            all_probabilities.append(
                probabilities[:, 1].cpu()
            )

            all_generator_ids.append(
                generator_ids.cpu()
            )

            progress.set_postfix(
                inference_ms=(
                    f"{inference_duration * 1000 / len(labels):.2f}"
                )
            )

    # ==================================================
    # COMPUTE FINAL METRICS
    # ==================================================

    print("\nCalculating evaluation metrics...")

    labels_tensor = torch.cat(all_labels)

    predictions_tensor = torch.cat(all_predictions)

    probabilities_tensor = torch.cat(all_probabilities)

    generator_tensor = torch.cat(all_generator_ids)

    total_images = len(labels_tensor)

    # ----------------------------------------------
    # Overall metrics
    # ----------------------------------------------

    metrics = calculate_classification_metrics(
        labels_tensor,
        predictions_tensor,
        probabilities_tensor
    )

    # ----------------------------------------------
    # Generator-wise metrics
    # ----------------------------------------------

    generator_metrics = calculate_generator_metrics(
        labels_tensor,
        predictions_tensor,
        generator_tensor
    )

    # ----------------------------------------------
    # Runtime measurements
    # ----------------------------------------------

    total_evaluation_seconds = (
        time.perf_counter() - total_evaluation_start
    )

    average_inference_ms = safe_divide(
        total_inference_seconds * 1000,
        total_images
    )

    peak_gpu_memory = (

        torch.cuda.max_memory_allocated(device)
        / (1024 ** 3)

        if device.type == "cuda"

        else 0.0
    )

    # ----------------------------------------------
    # Create final report
    # ----------------------------------------------

    report = {

        "model_name": model_name,

        "model_info": model_info,

        "evaluation_split": "test",

        "total_images": total_images,

        "class_mapping": CLASS_NAMES,

        "evaluation_device": str(device),

        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "CPU"
        ),

        "mixed_precision": amp_enabled,

        "inference_time_seconds": total_inference_seconds,

        "average_inference_ms_per_image": average_inference_ms,

        "total_evaluation_time_seconds": total_evaluation_seconds,

        "peak_gpu_memory_gb": peak_gpu_memory,

        "metrics": metrics,

        "generator_wise_performance": generator_metrics

    }

    # ----------------------------------------------
    # Save test report
    # ----------------------------------------------

    report_directory = MODEL_REPORT_DIRS[model_name]

    output_path = (
        report_directory / "test_metrics.json"
    )

    save_json(
        report,
        output_path
    )

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 60)

    print("FINAL TEST EVALUATION")

    print("=" * 60)

    print("Model:", model_name)

    print("Test images:", total_images)

    print("\nOVERALL METRICS")

    for key, value in metrics.items():

        if key not in {
            "confusion_matrix",
            "per_class"
        }:

            print(f"{key}: {value}")

    print("\nCONFUSION MATRIX")

    print(
        "[[TN, FP],"
    )

    print(
        " [FN, TP]]"
    )

    for row in metrics["confusion_matrix"]:

        print(row)

    print("\nPER-CLASS PERFORMANCE")

    for class_name, values in metrics["per_class"].items():

        print(f"\n{class_name}")

        for key, value in values.items():

            print(f"{key}: {value}")

    print("\nGENERATOR-WISE PERFORMANCE")

    for generator_name, values in generator_metrics.items():

        print(f"\n{generator_name}")

        for key, value in values.items():

            if key != "generator_id":

                print(f"{key}: {value}")

    print("\nRUNTIME")

    print(
        "Average inference time per image:",
        f"{average_inference_ms:.3f} ms"
    )

    print(
        "Peak GPU memory:",
        f"{peak_gpu_memory:.3f} GB"
    )

    print(
        "Total evaluation time:",
        f"{total_evaluation_seconds:.2f} seconds"
    )

    print("\nReport saved to:", output_path)

    print("\nEVALUATION COMPLETED SUCCESSFULLY!")

    return report


# ==================================================
# 11. COMMAND LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate trained AI image detection models."
    )

    parser.add_argument(
        "--model",
        choices=["vit", "efficientnet"],
        required=True,
        help="Select the trained model."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision."
    )

    args = parser.parse_args()

    evaluate_model(

        model_name=args.model,

        batch_size=args.batch_size,

        num_workers=args.num_workers,

        use_amp=not args.no_amp

    )


if __name__ == "__main__":

    main()
