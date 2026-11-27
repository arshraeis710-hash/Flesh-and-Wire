
import gc
import importlib
import tempfile

from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from core.dataset import TinyGenImageDataset

from core.train import (
    load_model,
    run_epoch,
    save_checkpoint,
    set_seed
)

from config import RANDOM_SEED


# ==================================================
# 1. DEVICE CONFIGURATION
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED = DEVICE.type == "cuda"

SMOKE_BATCH_SIZE = 2


# ==================================================
# 2. SELECT ONE IMAGE PER CLASS
# ==================================================

def get_balanced_indices(dataset):

    selected = {}

    for index, record in enumerate(dataset.records):

        label = record["label"]

        if label not in selected:

            selected[label] = index

        if len(selected) == 2:

            break

    if len(selected) != 2:

        raise RuntimeError(
            "Could not find examples from both classes."
        )

    return [
        selected[0],
        selected[1]
    ]


# ==================================================
# 3. CREATE SMALL TEST DATALOADERS
# ==================================================

def create_smoke_loader(split, transform):

    dataset = TinyGenImageDataset(
        split=split,
        transform=transform
    )

    indices = get_balanced_indices(dataset)

    subset = Subset(
        dataset,
        indices
    )

    loader = DataLoader(

        subset,

        batch_size=SMOKE_BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        pin_memory=AMP_ENABLED

    )

    return loader


# ==================================================
# 4. TEST ONE MODEL
# ==================================================

def test_model(model_name):

    print("\n" + "=" * 60)

    print(f"SMOKE TEST: {model_name.upper()}")

    print("=" * 60)

    set_seed(RANDOM_SEED)

    # ----------------------------------------------
    # Load model using the shared training interface
    # ----------------------------------------------

    print("\nLoading pretrained architecture...")

    model, transforms_dict, model_info = load_model(
        model_name
    )

    model = model.to(DEVICE)

    print("Model loaded successfully.")

    # ----------------------------------------------
    # Create training and validation loaders
    # ----------------------------------------------

    print("\nPreparing small dataset samples...")

    train_loader = create_smoke_loader(
        "train",
        transforms_dict["train"]
    )

    validation_loader = create_smoke_loader(
        "validation",
        transforms_dict["validation"]
    )

    # ----------------------------------------------
    # Inspect input batch
    # ----------------------------------------------

    first_batch = next(iter(train_loader))

    print(
        "Image shape:",
        first_batch["image"].shape
    )

    print(
        "Training labels:",
        first_batch["label"].tolist()
    )

    assert first_batch["image"].shape == (
        2, 3, 224, 224
    )

    assert set(
        first_batch["label"].tolist()
    ) == {0, 1}

    # ----------------------------------------------
    # Prepare loss and optimizer
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-5
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=AMP_ENABLED
    )

    # ----------------------------------------------
    # Training smoke test
    # ----------------------------------------------

    print("\nTesting forward and backward propagation...")

    before_update = next(
        model.parameters()
    ).detach().clone()

    train_metrics = run_epoch(

        model=model,

        loader=train_loader,

        criterion=criterion,

        device=DEVICE,

        optimizer=optimizer,

        scaler=scaler,

        training=True,

        accumulation_steps=1,

        amp_enabled=AMP_ENABLED

    )

    after_update = next(
        model.parameters()
    ).detach()

    print("Training loss:", train_metrics["loss"])

    if not torch.isfinite(
        torch.tensor(train_metrics["loss"])
    ):

        raise RuntimeError(
            "Training loss is not finite."
        )

    if torch.equal(before_update, after_update):

        raise RuntimeError(
            "Model weights did not update during training."
        )

    print("Optimizer update verified.")

    # ----------------------------------------------
    # Validation smoke test
    # ----------------------------------------------

    print("\nTesting validation...")

    validation_metrics = run_epoch(

        model=model,

        loader=validation_loader,

        criterion=criterion,

        device=DEVICE,

        training=False,

        amp_enabled=AMP_ENABLED

    )

    print(
        "Validation loss:",
        validation_metrics["loss"]
    )

    print(
        "Validation accuracy:",
        validation_metrics["accuracy"]
    )

    # ----------------------------------------------
    # Test checkpoint saving and restoration
    # ----------------------------------------------

    print("\nTesting checkpoint saving...")

    model_module = importlib.import_module(
        f"models.{model_name}"
    )

    # Use temporary storage so the smoke test
    # never overwrites actual model artifacts.

    with tempfile.TemporaryDirectory(
        prefix=f"{model_name}_smoke_test_"
    ) as temporary_directory:

        checkpoint_path = (
            Path(temporary_directory)
            / "smoke_test.pth"
        )

        save_checkpoint(

            model=model,

            model_name=model_name,

            model_info=model_info,

            epoch=1,

            metrics=validation_metrics,

            checkpoint_path=checkpoint_path

        )

        assert checkpoint_path.is_file()

        print("Checkpoint saved successfully.")

        # ------------------------------------------
        # Restore checkpoint
        # ------------------------------------------

        checkpoint = torch.load(

            checkpoint_path,

            map_location="cpu",

            weights_only=True

        )

        restored_model = model_module.build_model(
            pretrained=False
        )

        restored_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        restored_model.eval()

        print("Checkpoint restored successfully.")

        assert checkpoint["model_name"] == model_name

        assert checkpoint["class_to_idx"] == {
            "Original": 0,
            "AI-generated": 1
        }

    # ----------------------------------------------
    # Cleanup
    # ----------------------------------------------

    del model
    del restored_model
    del optimizer
    del scaler

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    print("\n" + "=" * 60)

    print(f"{model_name.upper()} SMOKE TEST PASSED")

    print("=" * 60)


# ==================================================
# 5. MAIN
# ==================================================

def main():

    print("AI IMAGE DETECTOR - TRAINING SMOKE TEST")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print(
        "Mixed precision:",
        AMP_ENABLED
    )

    for model_name in [
        "vit",
        "efficientnet"
    ]:

        test_model(model_name)

    print("\n" + "=" * 60)

    print("ALL MODEL SMOKE TESTS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
