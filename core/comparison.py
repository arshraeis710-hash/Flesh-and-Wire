"""Compare saved ViT and EfficientNet test-evaluation reports.

This module reads the JSON files created by core.evaluate. It does not load
model weights, access the image dataset, or perform inference.

Run from the project root:
    python -m core.comparison
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_VIT_REPORT = (
    PROJECT_ROOT / "reports" / "vit" / "test_metrics.json"
)

DEFAULT_EFFICIENTNET_REPORT = (
    PROJECT_ROOT / "reports" / "efficientnet" / "test_metrics.json"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "comparison" / "model_comparison.json"
)

CLASSIFICATION_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "macro_precision",
    "macro_recall",
    "macro_f1_score",
    "weighted_f1_score",
    "balanced_accuracy",
    "roc_auc",
)


class ComparisonError(Exception):
    """Raised when evaluation reports cannot be compared safely."""


# ============================================================
# 1. NUMERIC VALIDATION
# ============================================================

def as_finite_float(value: Any) -> float | None:
    """Return a finite float, or None when the value is not numeric."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    numeric_value = float(value)

    if not math.isfinite(numeric_value):
        return None

    return numeric_value


def require_dict(value: Any, description: str) -> dict[str, Any]:
    """Validate that a JSON value is an object/dictionary."""

    if not isinstance(value, dict):
        raise ComparisonError(
            f"{description} must be a JSON object."
        )

    return value


# ============================================================
# 2. LOAD AND VALIDATE EVALUATION REPORTS
# ============================================================

def load_evaluation_report(
    report_path: Path,
    expected_model_name: str,
) -> dict[str, Any]:

    """Load and validate one saved test-evaluation report."""

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Evaluation report not found for '{expected_model_name}': "
            f"{report_path}"
        )

    try:
        with report_path.open("r", encoding="utf-8") as file:
            report_data: Any = json.load(file)

    except json.JSONDecodeError as exc:
        raise ComparisonError(
            f"Invalid JSON in report '{report_path}': {exc}"
        ) from exc

    except OSError as exc:
        raise ComparisonError(
            f"Could not read report '{report_path}': {exc}"
        ) from exc

    report = require_dict(
        report_data,
        f"Report '{report_path}"
    )

    if report.get("model_name") != expected_model_name:
        raise ComparisonError(
            f"Expected model_name='{expected_model_name}' "
            f"in '{report_path}', but found "
            f"{report.get('model_name')!r}."
        )

    if report.get("evaluation_split") != "test":
        raise ComparisonError(
            f"Report '{report_path}' is not from the test split. "
            "Only untouched test reports are accepted."
        )

    total_images = report.get("total_images")

    if (
        not isinstance(total_images, int)
        or isinstance(total_images, bool)
        or total_images <= 0
    ):
        raise ComparisonError(
            f"Report '{report_path}' must contain "
            "a positive integer total_images."
        )

    metrics = require_dict(
        report.get("metrics"),
        f"metrics in '{report_path}'"
    )

    for metric_name in CLASSIFICATION_METRICS:

        raw_value = metrics.get(metric_name)

        # ROC-AUC may be null when a split contains only one class.
        if metric_name == "roc_auc" and raw_value is None:
            continue

        numeric_value = as_finite_float(raw_value)

        if numeric_value is None:
            raise ComparisonError(
                f"Metric '{metric_name}' in '{report_path}' "
                "must be a finite number."
            )

        if not 0.0 <= numeric_value <= 1.0:
            raise ComparisonError(
                f"Metric '{metric_name}' in '{report_path}' "
                "must be between 0 and 1."
            )

    require_dict(
        report.get("model_info"),
        f"model_info in '{report_path}'"
    )

    require_dict(
        report.get("class_mapping"),
        f"class_mapping in '{report_path}'"
    )

    require_dict(
        report.get("generator_wise_performance"),
        f"generator_wise_performance in '{report_path}'"
    )

    # Validate optional runtime values.
    optional_runtime_fields = (
        "inference_time_seconds",
        "average_inference_ms_per_image",
        "total_evaluation_time_seconds",
        "peak_gpu_memory_gb",
    )

    for field_name in optional_runtime_fields:

        raw_value = report.get(field_name)

        if raw_value is None:
            continue

        numeric_value = as_finite_float(raw_value)

        if numeric_value is None or numeric_value < 0:
            raise ComparisonError(
                f"Runtime field '{field_name}' in '{report_path}' "
                "must be a non-negative finite number."
            )

    # Validate confusion matrix.
    confusion_matrix = metrics.get("confusion_matrix")

    if confusion_matrix is not None:

        valid_matrix = (
            isinstance(confusion_matrix, list)
            and len(confusion_matrix) == 2
            and all(
                isinstance(row, list) and len(row) == 2
                for row in confusion_matrix
            )
            and all(
                isinstance(cell, int)
                and not isinstance(cell, bool)
                and cell >= 0
                for row in confusion_matrix
                for cell in row
            )
        )

        if not valid_matrix:
            raise ComparisonError(
                f"The confusion matrix in '{report_path}' "
                "must be a 2x2 matrix of non-negative integers."
            )

    return report


# ============================================================
# 3. CHECK REPORT COMPATIBILITY
# ============================================================

def validate_report_compatibility(
    vit_report: dict[str, Any],
    efficientnet_report: dict[str, Any],
) -> dict[str, Any]:

    """Check whether classification results have compatible test settings."""

    checks = {
        "same_evaluation_split": (
            vit_report.get("evaluation_split")
            == efficientnet_report.get("evaluation_split")
        ),

        "same_test_image_count": (
            vit_report.get("total_images")
            == efficientnet_report.get("total_images")
        ),

        "same_class_mapping": (
            vit_report.get("class_mapping")
            == efficientnet_report.get("class_mapping")
        ),
    }

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        raise ComparisonError(
            "The evaluation reports are not compatible. "
            "Failed checks: " + ", ".join(failed_checks)
        )

    return {
        "checks": checks,

        "same_evaluation_device": (
            vit_report.get("evaluation_device")
            == efficientnet_report.get("evaluation_device")
        ),

        "same_gpu_name": (
            vit_report.get("gpu_name")
            == efficientnet_report.get("gpu_name")
        ),

        "evaluation_device": vit_report.get("evaluation_device"),

        "gpu_name": vit_report.get("gpu_name"),

        "test_images": vit_report.get("total_images"),

        "evaluation_split": vit_report.get("evaluation_split"),

        "class_mapping": vit_report.get("class_mapping"),

        "note": (
            "Matching split name, image count, and class mapping do not "
            "prove that the exact same image manifest was used. "
            "This comparison assumes both reports used the "
            "project's shared test split."
        ),
    }


# ============================================================
# 4. COMPARE CLASSIFICATION METRICS
# ============================================================

def compare_metric(
    vit_value: Any,
    efficientnet_value: Any,
) -> dict[str, Any]:

    """Compare one metric where a higher value is better."""

    vit_number = as_finite_float(vit_value)

    efficientnet_number = as_finite_float(
        efficientnet_value
    )

    if vit_number is None or efficientnet_number is None:

        difference = None
        difference_pp = None
        winner = "not_available"

    else:

        difference = vit_number - efficientnet_number

        difference_pp = difference * 100.0

        if math.isclose(difference, 0.0, abs_tol=1e-12):
            winner = "tie"

        else:
            winner = (
                "vit"
                if difference > 0
                else "efficientnet"
            )

    return {
        "vit": vit_number,

        "efficientnet": efficientnet_number,

        "difference_vit_minus_efficientnet": difference,

        "difference_percentage_points": difference_pp,

        "winner": winner,

        "direction": "higher_is_better",
    }


# ============================================================
# 5. ESTIMATE MODEL PARAMETERS
# ============================================================

def parse_parameter_estimate(
    parameters_text: Any,
) -> int | None:

    """Parse descriptions such as 'Approximately 4.01 million'."""

    if not isinstance(parameters_text, str):
        return None

    match = re.search(
        r"([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)",
        parameters_text,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    quantity = float(
        match.group(1).replace(",", "")
    )

    multiplier = {
        "thousand": 1_000,
        "million": 1_000_000,
        "billion": 1_000_000_000,
    }[match.group(2).lower()]

    return int(round(quantity * multiplier))


# ============================================================
# 6. COMPUTATIONAL PERFORMANCE COMPARISON
# ============================================================

def compare_runtime(
    vit_report: dict[str, Any],
    efficientnet_report: dict[str, Any],
) -> dict[str, Any]:

    """Compare runtime observations and disclose missing benchmark controls."""

    vit_batch_size = vit_report.get("batch_size")

    efficientnet_batch_size = efficientnet_report.get(
        "batch_size"
    )

    vit_workers = vit_report.get("num_workers")

    efficientnet_workers = efficientnet_report.get(
        "num_workers"
    )

    batch_sizes_recorded = (
        isinstance(vit_batch_size, int)
        and not isinstance(vit_batch_size, bool)
        and isinstance(efficientnet_batch_size, int)
        and not isinstance(efficientnet_batch_size, bool)
    )

    workers_recorded = (
        isinstance(vit_workers, int)
        and not isinstance(vit_workers, bool)
        and isinstance(efficientnet_workers, int)
        and not isinstance(efficientnet_workers, bool)
    )

    mixed_precision_recorded = (
        isinstance(vit_report.get("mixed_precision"), bool)
        and isinstance(
            efficientnet_report.get("mixed_precision"),
            bool
        )
    )

    # Read latency and memory safely.
    vit_latency = as_finite_float(
        vit_report.get("average_inference_ms_per_image")
    )

    efficientnet_latency = as_finite_float(
        efficientnet_report.get("average_inference_ms_per_image")
    )

    vit_memory = as_finite_float(
        vit_report.get("peak_gpu_memory_gb")
    )

    efficientnet_memory = as_finite_float(
        efficientnet_report.get("peak_gpu_memory_gb")
    )

    # Calculate inference speed ratio.
    latency_ratio = None

    if (
        vit_latency is not None
        and efficientnet_latency is not None
        and efficientnet_latency > 0
    ):
        latency_ratio = (
            vit_latency / efficientnet_latency
        )

    # Calculate GPU memory ratio.
    memory_ratio = None

    if (
        vit_memory is not None
        and efficientnet_memory is not None
        and efficientnet_memory > 0
    ):
        memory_ratio = (
            vit_memory / efficientnet_memory
        )

    settings_recorded = (
        batch_sizes_recorded
        and workers_recorded
        and mixed_precision_recorded
    )

    settings_match = False

    if settings_recorded:

        settings_match = (
            vit_batch_size == efficientnet_batch_size
            and vit_workers == efficientnet_workers
            and vit_report.get("mixed_precision")
            == efficientnet_report.get("mixed_precision")
        )

    same_device = (
        vit_report.get("evaluation_device")
        == efficientnet_report.get("evaluation_device")
    )

    same_gpu = (
        vit_report.get("gpu_name")
        == efficientnet_report.get("gpu_name")
    )

    caveats: list[str] = []

    if settings_match and same_device and same_gpu:

        benchmark_status = "matched_recorded_settings"

    else:

        benchmark_status = "indicative_not_fully_controlled"

        if not settings_recorded:

            caveats.append(
                "Batch size and/or DataLoader worker count were not saved "
                "in the evaluation reports, so the benchmark settings "
                "cannot be verified from the reports alone. The evaluator "
                "defaults used for these runs were batch size 4 for ViT "
                "and 16 for EfficientNet, with 0 workers. Runtime and "
                "peak memory should therefore be treated as indicative, "
                "not as a same-batch test."
            )

        elif not settings_match:

            caveats.append(
                "The recorded batch size, worker count, or mixed-precision "
                "settings differ between models. Runtime and memory are "
                "not a fully controlled comparison."
            )

    if not same_device:

        caveats.append(
            "The two reports were not evaluated on the same device type."
        )

    if not same_gpu:

        caveats.append(
            "The reports identify different GPU devices, limiting "
            "direct runtime and memory comparison."
        )

    # Estimate model parameter counts.
    parameter_counts = {
        "vit": parse_parameter_estimate(
            vit_report.get("model_info", {}).get("parameters")
        ),

        "efficientnet": parse_parameter_estimate(
            efficientnet_report.get("model_info", {}).get("parameters")
        ),
    }

    parameter_ratio = None

    vit_parameters = parameter_counts["vit"]

    efficientnet_parameters = parameter_counts["efficientnet"]

    if (
        vit_parameters is not None
        and efficientnet_parameters is not None
        and efficientnet_parameters > 0
    ):
        parameter_ratio = (
            vit_parameters / efficientnet_parameters
        )

    return {
        "benchmark_status": benchmark_status,

        "settings_recorded": {
            "batch_size": batch_sizes_recorded,
            "num_workers": workers_recorded,
            "mixed_precision": mixed_precision_recorded,
        },

        "settings": {
            "vit": {
                "batch_size": vit_batch_size,
                "num_workers": vit_workers,
                "mixed_precision": vit_report.get("mixed_precision"),
            },

            "efficientnet": {
                "batch_size": efficientnet_batch_size,
                "num_workers": efficientnet_workers,
                "mixed_precision": efficientnet_report.get(
                    "mixed_precision"
                ),
            },
        },

        "average_inference_ms_per_image": {
            "vit": vit_latency,

            "efficientnet": efficientnet_latency,

            "measured_speed_ratio_vit_over_efficientnet": latency_ratio,

            "measured_faster_model": (
                "efficientnet"
                if latency_ratio is not None and latency_ratio > 1
                else "vit"
                if latency_ratio is not None and latency_ratio < 1
                else "tie"
                if latency_ratio is not None
                else "not_available"
            ),
        },

        "peak_gpu_memory_gb": {
            "vit": vit_memory,

            "efficientnet": efficientnet_memory,

            "measured_memory_ratio_vit_over_efficientnet": memory_ratio,
        },

        "total_evaluation_time_seconds": {
            "vit": as_finite_float(
                vit_report.get("total_evaluation_time_seconds")
            ),

            "efficientnet": as_finite_float(
                efficientnet_report.get(
                    "total_evaluation_time_seconds"
                )
            ),
        },

        "estimated_parameter_count": {
            **parameter_counts,

            "vit_to_efficientnet_ratio": parameter_ratio,

            "note": (
                "Estimated from model_info parameter descriptions; "
                "these are not measured checkpoint file sizes."
            ),
        },

        "inference_timing_scope": (
            "The evaluator's timed interval includes image and label "
            "transfer to the device, model forward pass, "
            "probability/prediction calculation, and CUDA synchronization. "
            "It excludes DataLoader waiting and image loading/preprocessing "
            "time."
        ),

        "caveats": caveats,
    }


# ============================================================
# 7. GENERATOR-WISE PERFORMANCE COMPARISON
# ============================================================

def compare_generators(
    vit_report: dict[str, Any],
    efficientnet_report: dict[str, Any],
) -> dict[str, Any]:

    """Compare real-image and AI-generator detection rates."""

    vit_generators = vit_report.get(
        "generator_wise_performance",
        {}
    )

    efficientnet_generators = efficientnet_report.get(
        "generator_wise_performance",
        {}
    )

    comparisons: dict[str, Any] = {}

    generator_names = sorted(
        set(vit_generators) | set(efficientnet_generators)
    )

    for generator_name in generator_names:

        vit_values = vit_generators.get(generator_name)

        efficientnet_values = efficientnet_generators.get(
            generator_name
        )

        if (
            not isinstance(vit_values, dict)
            or not isinstance(efficientnet_values, dict)
        ):

            comparisons[generator_name] = {
                "vit": vit_values,
                "efficientnet": efficientnet_values,
                "comparison_available": False,
            }

            continue

        rate_key = (
            "original_detection_rate"
            if generator_name.lower() == "real"
            else "ai_detection_rate"
        )

        rate_comparison = compare_metric(
            vit_values.get(rate_key),
            efficientnet_values.get(rate_key),
        )

        comparisons[generator_name] = {
            "comparison_available": True,

            "rate_name": rate_key,

            "vit": vit_values,

            "efficientnet": efficientnet_values,

            "detection_rate_comparison": rate_comparison,
        }

    return comparisons


# ============================================================
# 8. BUILD COMPLETE COMPARISON REPORT
# ============================================================

def build_comparison(
    vit_report: dict[str, Any],
    efficientnet_report: dict[str, Any],
) -> dict[str, Any]:

    """Build a complete JSON-serializable comparison report."""

    compatibility = validate_report_compatibility(
        vit_report,
        efficientnet_report,
    )

    vit_metrics = vit_report["metrics"]

    efficientnet_metrics = efficientnet_report["metrics"]

    classification_comparison = {
        metric_name: compare_metric(
            vit_metrics.get(metric_name),
            efficientnet_metrics.get(metric_name),
        )
        for metric_name in CLASSIFICATION_METRICS
    }

    macro_f1_winner = classification_comparison[
        "macro_f1_score"
    ]["winner"]

    if macro_f1_winner in {"vit", "efficientnet"}:
        classification_leader = macro_f1_winner
    else:
        classification_leader = "tie_or_not_available"

    metric_wins = {
        model_name: sum(
            1
            for metric in classification_comparison.values()
            if metric["winner"] == model_name
        )
        for model_name in ("vit", "efficientnet")
    }

    vit_info = vit_report["model_info"]

    efficientnet_info = efficientnet_report["model_info"]

    return {
        "schema_version": 1,

        "comparison_type": "saved_test_evaluation_reports",

        "models": {
            "vit": {
                "model_name": vit_info.get("name", "ViT"),

                "architecture": vit_info.get("architecture"),

                "parameters_description": vit_info.get("parameters"),

                "pretrained_dataset": vit_info.get("pretrained_dataset"),
            },

            "efficientnet": {
                "model_name": efficientnet_info.get(
                    "name",
                    "EfficientNet"
                ),

                "architecture": efficientnet_info.get("architecture"),

                "parameters_description": efficientnet_info.get(
                    "parameters"
                ),

                "pretrained_dataset": efficientnet_info.get(
                    "pretrained_dataset"
                ),
            },
        },

        "evaluation_compatibility": compatibility,

        "classification_metrics": classification_comparison,

        "confusion_matrices": {
            "layout": "[[TN, FP], [FN, TP]]",

            "vit": vit_metrics.get("confusion_matrix"),

            "efficientnet": efficientnet_metrics.get(
                "confusion_matrix"
            ),
        },

        "per_class_metrics": {
            "vit": vit_metrics.get("per_class"),

            "efficientnet": efficientnet_metrics.get("per_class"),
        },

        "generator_wise_comparison": compare_generators(
            vit_report,
            efficientnet_report,
        ),

        "computational_comparison": compare_runtime(
            vit_report,
            efficientnet_report,
        ),

        "summary": {
            "classification_leader_by_macro_f1": classification_leader,

            "classification_metric_wins": metric_wins,

            "interpretation": (
                "The classification leader is selected using macro "
                "F1-score. Runtime and memory observations are reported "
                "separately and must be interpreted with the "
                "benchmark caveats."
            ),

            "training_time_included": False,

            "training_time_note": (
                "Training duration is not present in the supplied "
                "test evaluation reports and is therefore not inferred here."
            ),
        },
    }


# ============================================================
# 9. SAVE COMPARISON REPORT
# ============================================================

def save_comparison_report(
    comparison: dict[str, Any],
    output_path: Path,
) -> None:

    """Save the consolidated report atomically."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                comparison,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

        temporary_path.replace(output_path)

    except OSError:

        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass

        raise


# ============================================================
# 10. DISPLAY COMPARISON SUMMARY
# ============================================================

def print_comparison_summary(
    comparison: dict[str, Any],
) -> None:

    """Print a readable comparison summary in the terminal."""

    print("\n" + "=" * 64)

    print("AI IMAGE DETECTOR - MODEL COMPARISON")

    print("=" * 64)

    compatibility = comparison["evaluation_compatibility"]

    print(
        f"Evaluation split: {compatibility['evaluation_split']}"
    )

    print(
        f"Test images: {compatibility['test_images']:,}"
    )

    print(
        f"Device: {compatibility.get('evaluation_device')}"
    )

    print(
        f"GPU: {compatibility.get('gpu_name')}"
    )

    # Classification metrics.
    print("\nCLASSIFICATION METRICS")

    print(
        f"{'Metric':<22} {'ViT':>10} "
        f"{'EfficientNet':>14} {'Winner':>14}"
    )

    print("-" * 64)

    for metric_name, result in comparison[
        "classification_metrics"
    ].items():

        vit_value = result["vit"]

        efficientnet_value = result["efficientnet"]

        vit_text = (
            f"{vit_value * 100:.2f}%"
            if vit_value is not None
            else "N/A"
        )

        efficientnet_text = (
            f"{efficientnet_value * 100:.2f}%"
            if efficientnet_value is not None
            else "N/A"
        )

        print(
            f"{metric_name:<22} "
            f"{vit_text:>10} "
            f"{efficientnet_text:>14} "
            f"{result['winner']:>14}"
        )

    # Computational comparison.
    compute = comparison["computational_comparison"]

    latency = compute["average_inference_ms_per_image"]

    memory = compute["peak_gpu_memory_gb"]

    parameters = compute["estimated_parameter_count"]

    def display_number(
        value: Any,
        suffix: str,
    ) -> str:

        number = as_finite_float(value)

        if number is None:
            return "N/A"

        return f"{number:.3f}{suffix}"

    print("\nCOMPUTATIONAL COMPARISON")

    print(
        "Average inference/image: "
        f"ViT={display_number(latency['vit'], ' ms')}, "
        f"EfficientNet={display_number(latency['efficientnet'], ' ms')}"
    )

    print(
        "Peak GPU memory: "
        f"ViT={display_number(memory['vit'], ' GB')}, "
        f"EfficientNet={display_number(memory['efficientnet'], ' GB')}"
    )

    vit_params = parameters["vit"]

    efficientnet_params = parameters["efficientnet"]

    vit_params_text = (
        f"{vit_params:,}"
        if isinstance(vit_params, int)
        else "N/A"
    )

    efficientnet_params_text = (
        f"{efficientnet_params:,}"
        if isinstance(efficientnet_params, int)
        else "N/A"
    )

    print(
        "Estimated parameters: "
        f"ViT={vit_params_text}, "
        f"EfficientNet={efficientnet_params_text}"
    )

    print(
        f"Runtime benchmark status: {compute['benchmark_status']}"
    )

    for caveat in compute["caveats"]:
        print(f"NOTE: {caveat}")

    # Generator-wise comparison.
    print("\nGENERATOR-WISE DETECTION")

    for generator_name, result in comparison[
        "generator_wise_comparison"
    ].items():

        if not result.get("comparison_available"):

            print(
                f"{generator_name}: comparison unavailable"
            )

            continue

        rates = result["detection_rate_comparison"]

        vit_rate = as_finite_float(rates["vit"])

        efficientnet_rate = as_finite_float(
            rates["efficientnet"]
        )

        vit_text = (
            f"{vit_rate * 100:.2f}%"
            if vit_rate is not None
            else "N/A"
        )

        efficientnet_text = (
            f"{efficientnet_rate * 100:.2f}%"
            if efficientnet_rate is not None
            else "N/A"
        )

        print(
            f"{generator_name:<14} "
            f"ViT={vit_text:>8}  "
            f"EfficientNet={efficientnet_text:>8}"
        )

    # Final summary.
    summary = comparison["summary"]

    wins = summary["classification_metric_wins"]

    print("\nOVERALL INTERPRETATION")

    print(
        "Classification leader (macro F1): "
        f"{summary['classification_leader_by_macro_f1']}"
    )

    print(
        f"Metric wins: ViT={wins['vit']}, "
        f"EfficientNet={wins['efficientnet']}"
    )

    print(
        "Training duration: not included in these test reports."
    )

    print("=" * 64)


# ============================================================
# 11. COMMAND LINE INTERFACE
# ============================================================

def parse_args() -> argparse.Namespace:

    """Read optional report and output paths from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare saved ViT and EfficientNet test-evaluation reports."
        )
    )

    parser.add_argument(
        "--vit-report",
        type=Path,
        default=DEFAULT_VIT_REPORT,
        help="Path to the ViT test_metrics.json report.",
    )

    parser.add_argument(
        "--efficientnet-report",
        type=Path,
        default=DEFAULT_EFFICIENTNET_REPORT,
        help="Path to the EfficientNet test_metrics.json report.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination for the consolidated comparison JSON.",
    )

    return parser.parse_args()


def main() -> int:

    args = parse_args()

    try:

        vit_report = load_evaluation_report(
            args.vit_report,
            "vit",
        )

        efficientnet_report = load_evaluation_report(
            args.efficientnet_report,
            "efficientnet",
        )

        comparison = build_comparison(
            vit_report,
            efficientnet_report,
        )

        save_comparison_report(
            comparison,
            args.output,
        )

        print_comparison_summary(comparison)

        print(
            f"\nComparison report saved to: "
            f"{args.output.resolve()}"
        )

        return 0

    except (
        ComparisonError,
        FileNotFoundError,
        OSError,
    ) as exc:

        print(
            f"\nCOMPARISON FAILED: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())