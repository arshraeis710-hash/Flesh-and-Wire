import argparse
import importlib
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from core.dataset import TinyGenImageDataset
from config import (
    CLASS_TO_IDX,
    RANDOM_SEED,
    MODEL_ARTIFACT_DIRS,
    MODEL_METRICS_PATHS,
)


# ==================================================
# 1. MODEL TRAINING CONFIGURATIONS
# ==================================================

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "vit": {
        "epochs": 10,
        "batch_size": 2,
        "learning_rate": 2e-5,
        "weight_decay": 0.05,
        "gradient_accumulation_steps": 8,
        "num_workers": 0,
        "early_stopping_patience": 4,
    },
    "efficientnet": {
        "epochs": 10,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "gradient_accumulation_steps": 4,
        "num_workers": 0,
        "early_stopping_patience": 4,
    },
}


# ==================================================
# 2. REPRODUCIBILITY AND DEVICE
# ==================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python and PyTorch random seeds."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA when available; otherwise use CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\nGPU detected:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("\nCUDA unavailable. Using CPU.")
    return device


# ==================================================
# 3. DYNAMIC MODEL LOADING
# ==================================================

def load_model(model_name: str, pretrained: bool = True):
    """Load a model module implementing the shared interface."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    model_module = importlib.import_module(f"models.{model_name}")
    model = model_module.build_model(pretrained=pretrained)
    transforms_dict = model_module.get_transforms(model)
    model_info = model_module.get_model_info()

    required_transforms = {"train", "validation", "test"}
    if not required_transforms.issubset(transforms_dict.keys()):
        raise ValueError(
            "Model must provide train, validation and test transformations."
        )

    return model, transforms_dict, model_info


# ==================================================
# 4. DATA LOADERS
# ==================================================

def create_data_loaders(
    transforms_dict: dict,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    splits: tuple[str, ...] = ("train", "validation"),
) -> dict[str, DataLoader]:
    """Create loaders. Training is shuffled; evaluation splits are not."""
    loaders: dict[str, DataLoader] = {}

    for split in splits:
        dataset = TinyGenImageDataset(
            split=split,
            transform=transforms_dict[split],
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

    return loaders


# ==================================================
# 5. METRICS
# ==================================================

def calculate_metrics(confusion_matrix: torch.Tensor) -> dict[str, Any]:
    """Calculate binary metrics; class 1 is AI-generated."""
    tn, fp, fn, tp = (
        confusion_matrix.detach().cpu().flatten().tolist()
    )
    total = tn + fp + fn + tp

    accuracy = (tn + tp) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


# ==================================================
# 6. ONE TRAINING OR VALIDATION EPOCH
# ==================================================

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    training: bool = False,
    accumulation_steps: int = 1,
    amp_enabled: bool = False,
) -> dict[str, Any]:
    """Run one epoch. AMP is intentionally used for training only."""
    if accumulation_steps < 1:
        raise ValueError("Gradient accumulation steps must be at least 1.")

    model.train(training)
    total_loss = 0.0
    total_images = 0
    # Accumulate the confusion matrix on CPU to avoid an unnecessary
    # CUDA bincount operation for every batch.
    confusion_matrix = torch.zeros((2, 2), dtype=torch.long, device="cpu")

    active_optimizer: torch.optim.Optimizer | None = None
    active_scaler: torch.amp.GradScaler | None = None

    if training:
        if optimizer is None:
            raise ValueError("Optimizer is required during training.")
        if scaler is None:
            raise ValueError("Gradient scaler is required during training.")
        active_optimizer = cast(torch.optim.Optimizer, optimizer)
        active_scaler = cast(torch.amp.GradScaler, scaler)
        active_optimizer.zero_grad(set_to_none=True)

    total_batches = len(loader)
    if total_batches == 0:
        raise RuntimeError("The DataLoader contains no batches.")

    progress = tqdm(
        loader,
        desc="Training" if training else "Validating (FP32)",
        leave=False,
    )

    for batch_index, batch in enumerate(progress):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(
            device,
            dtype=torch.long,
            non_blocking=True,
        )

        current_group_size = 1
        if training:
            group_start = (batch_index // accumulation_steps) * accumulation_steps
            group_end = min(group_start + accumulation_steps, total_batches)
            current_group_size = group_end - group_start

        # Critical stability change: validation always executes in FP32.
        # CUDA autocast/FP16 is enabled only during training when requested.
        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if training and amp_enabled and device.type == "cuda"
            else nullcontext()
        )

        with torch.set_grad_enabled(training):
            with amp_context:
                logits = model(images)
                loss = criterion(logits, labels)

            if logits.ndim != 2 or logits.shape[1] != 2:
                raise RuntimeError(
                    f"Expected model output shape [batch, 2], got {tuple(logits.shape)}."
                )
            if not torch.isfinite(loss).all().item():
                raise RuntimeError("Non-finite loss encountered.")

            if training:
                assert active_optimizer is not None
                assert active_scaler is not None

                scaled_loss = loss / current_group_size
                active_scaler.scale(scaled_loss).backward()

                update_weights = (
                    (batch_index + 1) % accumulation_steps == 0
                    or batch_index + 1 == total_batches
                )

                if update_weights:
                    active_scaler.unscale_(active_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                    )
                    active_scaler.step(active_optimizer)
                    active_scaler.update()
                    active_optimizer.zero_grad(set_to_none=True)

        batch_size_actual = labels.size(0)
        total_loss += loss.detach().float().item() * batch_size_actual
        total_images += batch_size_actual

        predictions = torch.argmax(logits.detach(), dim=1)
        encoded = (labels * 2 + predictions).detach().cpu()
        confusion_matrix += torch.bincount(
            encoded,
            minlength=4,
        ).reshape(2, 2)

        progress.set_postfix(loss=f"{loss.detach().float().item():.4f}")

    average_loss = total_loss / total_images if total_images else 0.0
    metrics = calculate_metrics(confusion_matrix)
    metrics["loss"] = average_loss
    return metrics


# ==================================================
# 7. CHECKPOINT HELPERS
# ==================================================

def _to_cpu(value: Any) -> Any:
    """Recursively move tensors in optimizer state to CPU before saving."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def save_checkpoint(
    model: nn.Module,
    model_name: str,
    model_info: dict,
    epoch: int,
    metrics: dict,
    checkpoint_path: Path,
) -> None:
    """Save the best inference checkpoint (model weights only)."""
    state_dict = {
        name: parameter.detach().cpu()
        for name, parameter in model.state_dict().items()
    }
    checkpoint = {
        "model_name": model_name,
        "model_info": model_info,
        "model_state_dict": state_dict,
        "class_to_idx": CLASS_TO_IDX,
        "input_size": 224,
        "best_epoch": epoch,
        "validation_metrics": metrics,
    }
    _atomic_torch_save(checkpoint, checkpoint_path)


def save_training_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    model_name: str,
    model_info: dict,
    epoch: int,
    settings: dict[str, Any],
    amp_enabled: bool,
    best_f1: float,
    best_metrics: dict[str, Any] | None,
    epochs_without_improvement: int,
    history: list[dict[str, Any]],
    accumulated_training_seconds: float,
    checkpoint_path: Path,
) -> None:
    """Save all state required to resume after the last completed epoch."""
    payload = {
        "checkpoint_type": "resumable_training",
        "model_name": model_name,
        "model_info": model_info,
        "model_state_dict": _to_cpu(model.state_dict()),
        "optimizer_state_dict": _to_cpu(optimizer.state_dict()),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "class_to_idx": CLASS_TO_IDX,
        "input_size": 224,
        "completed_epoch": epoch,
        "training_configuration": settings,
        "amp_enabled": amp_enabled,
        "best_f1": best_f1,
        "best_metrics": best_metrics,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "accumulated_training_seconds": accumulated_training_seconds,
    }
    _atomic_torch_save(payload, checkpoint_path)


def save_json(data: dict, file_path: Path) -> None:
    """Atomically save a JSON report."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)
    temporary_path.replace(file_path)


# ==================================================
# 8. MAIN TRAINING FUNCTION
# ==================================================

def train_model(
    model_name: str,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    num_workers: int | None = None,
    gradient_accumulation_steps: int | None = None,
    use_amp: bool = True,
    resume: bool = False,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Train a selected model, with optional epoch-boundary resumption."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")
    if resume and overwrite_existing:
        raise ValueError("Use either --resume or --overwrite-existing, not both.")

    settings = MODEL_CONFIGS[model_name].copy()
    overrides = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_workers": num_workers,
        "gradient_accumulation_steps": gradient_accumulation_steps,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value

    if settings["epochs"] < 1:
        raise ValueError("Epochs must be at least 1.")
    if settings["batch_size"] < 1:
        raise ValueError("Batch size must be at least 1.")
    if settings["num_workers"] < 0:
        raise ValueError("Number of workers cannot be negative.")
    if settings["gradient_accumulation_steps"] < 1:
        raise ValueError("Gradient accumulation steps must be at least 1.")

    artifact_dir = MODEL_ARTIFACT_DIRS[model_name]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = artifact_dir / "best_model.pth"
    latest_checkpoint_path = artifact_dir / "latest_checkpoint.pth"
    metrics_path = MODEL_METRICS_PATHS[model_name]
    history_path = metrics_path.parent / "training_history.json"

    existing_training_files = [
        best_checkpoint_path,
        latest_checkpoint_path,
        metrics_path,
        history_path,
    ]

    if resume and not latest_checkpoint_path.is_file():
        raise FileNotFoundError(
            "No resumable latest_checkpoint.pth exists. "
            "A best_model.pth file alone does not contain optimizer/scheduler state."
        )

    if not resume and not overwrite_existing:
        existing = [path for path in existing_training_files if path.exists()]
        if existing:
            formatted = "\n".join(str(path) for path in existing)
            raise FileExistsError(
                "Existing model artifacts were found; refusing to overwrite them.\n"
                f"{formatted}\n"
                "Use --resume to continue from latest_checkpoint.pth, or archive the "
                "existing run and explicitly use --overwrite-existing for a new run."
            )

    set_seed()
    device = get_device()
    amp_enabled = device.type == "cuda" and use_amp

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print("\n" + "=" * 60)
    print(f"TRAINING MODEL: {model_name.upper()}")
    print("=" * 60)
    print("Mixed precision for training:", amp_enabled)
    print("Validation precision: FP32")

    # On resume, instantiate the architecture without downloading pretrained
    # weights; the resumable checkpoint supplies the trained model parameters.
    model, transforms_dict, model_info = load_model(
        model_name,
        pretrained=not resume,
    )
    model = model.to(device)

    loaders = create_data_loaders(
        transforms_dict=transforms_dict,
        batch_size=settings["batch_size"],
        num_workers=settings["num_workers"],
        device=device,
        splits=("train", "validation"),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_metrics: dict[str, Any] | None = None
    epochs_without_improvement = 0
    start_epoch = 1
    previous_training_seconds = 0.0

    if resume:
        print("\nLoading resumable checkpoint...")
        resume_payload = torch.load(
            latest_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if resume_payload.get("checkpoint_type") != "resumable_training":
            raise ValueError("The latest checkpoint is not a resumable training checkpoint.")
        if resume_payload.get("model_name") != model_name:
            raise ValueError("Checkpoint model name does not match the requested model.")
        if resume_payload.get("class_to_idx") != CLASS_TO_IDX:
            raise ValueError("Checkpoint class mapping does not match current configuration.")
        if resume_payload.get("training_configuration") != settings:
            raise ValueError(
                "Training settings differ from the saved run. "
                "Resume with the same epochs, batch size, learning rate, workers and "
                "gradient accumulation settings used previously."
            )

        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])

        saved_amp_enabled = bool(resume_payload.get("amp_enabled", False))
        if saved_amp_enabled and amp_enabled:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        elif saved_amp_enabled != amp_enabled:
            print(
                "WARNING: AMP setting changed since the checkpoint. "
                "Optimizer/scheduler states will be restored, but the gradient scaler "
                "will be reset."
            )

        completed_epoch = int(resume_payload["completed_epoch"])
        start_epoch = completed_epoch + 1
        best_f1 = float(resume_payload["best_f1"])
        best_metrics = resume_payload.get("best_metrics")
        epochs_without_improvement = int(
            resume_payload["epochs_without_improvement"]
        )
        history = resume_payload.get("history", [])
        previous_training_seconds = float(
            resume_payload.get("accumulated_training_seconds", 0.0)
        )

        print(f"Resuming after completed epoch {completed_epoch}.")

    print("\nTRAINING CONFIGURATION")
    for key, value in settings.items():
        print(f"{key}: {value}")
    print("Device:", device)
    print("Mixed precision (training only):", amp_enabled)
    print(
        "Effective batch size:",
        settings["batch_size"] * settings["gradient_accumulation_steps"],
    )

    if start_epoch > settings["epochs"]:
        print(
            f"Checkpoint already reached epoch {start_epoch - 1}, "
            f"which meets/exceeds requested total epochs {settings['epochs']}."
        )

    segment_start = time.perf_counter()

    for epoch in range(start_epoch, settings["epochs"] + 1):
        epoch_start = time.perf_counter()
        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{settings['epochs']}")
        print("=" * 60)

        train_metrics = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            training=True,
            accumulation_steps=settings["gradient_accumulation_steps"],
            amp_enabled=amp_enabled,
        )

        # Validation explicitly runs in FP32 to avoid extending the AMP path
        # into validation, where the earlier run encountered a CUDA fault.
        validation_metrics = run_epoch(
            model=model,
            loader=loaders["validation"],
            criterion=criterion,
            device=device,
            training=False,
            amp_enabled=False,
        )

        scheduler.step(validation_metrics["loss"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_duration = time.perf_counter() - epoch_start

        print("\nTRAIN METRICS")
        for key, value in train_metrics.items():
            if key != "confusion_matrix":
                print(f"{key}: {value:.4f}")

        print("\nVALIDATION METRICS (FP32)")
        for key, value in validation_metrics.items():
            if key != "confusion_matrix":
                print(f"{key}: {value:.4f}")

        print(f"\nLearning rate: {current_lr:.8f}")
        print(f"Epoch duration: {epoch_duration:.2f} seconds")

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": current_lr,
            "duration_seconds": epoch_duration,
        })
        save_json({"epochs": history}, history_path)

        current_f1 = float(validation_metrics["f1_score"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_metrics = validation_metrics.copy()
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                model_name=model_name,
                model_info=model_info,
                epoch=epoch,
                metrics=validation_metrics,
                checkpoint_path=best_checkpoint_path,
            )
            print("\nBest model checkpoint saved!")
        else:
            epochs_without_improvement += 1

        # Save a full resumable checkpoint after every completed epoch.
        # If an error occurs partway through the next epoch, this file
        # remains the most recent fully completed epoch.
        elapsed_this_run = time.perf_counter() - segment_start
        save_training_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            model_name=model_name,
            model_info=model_info,
            epoch=epoch,
            settings=settings,
            amp_enabled=amp_enabled,
            best_f1=best_f1,
            best_metrics=best_metrics,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            accumulated_training_seconds=(
                previous_training_seconds + elapsed_this_run
            ),
            checkpoint_path=latest_checkpoint_path,
        )
        print("Resumable checkpoint saved for epoch", epoch)

        if (
            epochs_without_improvement
            >= settings["early_stopping_patience"]
        ):
            print("\nEarly stopping: validation F1 has not improved.")
            break

    total_training_time = previous_training_seconds + (
        time.perf_counter() - segment_start
    )
    peak_gpu_memory = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )

    final_report = {
        "model_name": model_name,
        "model_info": model_info,
        "training_configuration": settings,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "CPU"
        ),
        "mixed_precision_training": amp_enabled,
        "validation_precision": "FP32",
        "training_time_seconds": total_training_time,
        "peak_gpu_memory_gb": peak_gpu_memory,
        "best_metrics": best_metrics,
        "best_checkpoint": str(best_checkpoint_path),
        "latest_resumable_checkpoint": str(latest_checkpoint_path),
        "completed_epochs": len(history),
        "history": history,
    }
    save_json(final_report, metrics_path)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("Best validation F1:", best_f1)
    print(f"Training time: {total_training_time / 60:.2f} minutes")
    print(f"Peak GPU memory: {peak_gpu_memory:.2f} GB")
    print("Best checkpoint:", best_checkpoint_path)
    print("Latest resumable checkpoint:", latest_checkpoint_path)
    print("Metrics report:", metrics_path)
    return final_report


# ==================================================
# 9. COMMAND LINE INTERFACE
# ==================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shared AI Image Detector training engine."
    )
    parser.add_argument(
        "--model",
        choices=["vit", "efficientnet"],
        required=True,
        help="Select the model to train.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision during training.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest epoch-boundary checkpoint.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Explicitly start a new run even if model artifacts already exist.",
    )

    args = parser.parse_args()
    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        use_amp=not args.no_amp,
        resume=args.resume,
        overwrite_existing=args.overwrite_existing,
    )


if __name__ == "__main__":
    main()
