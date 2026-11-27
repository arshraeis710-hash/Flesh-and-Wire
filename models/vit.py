
import timm
import torch.nn as nn

from timm.data.config import resolve_model_data_config

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from config import IMAGE_SIZE, NUM_CLASSES


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

MODEL_NAME = "vit_base_patch32_224.orig_in21k"

MODEL_DISPLAY_NAME = "Vision Transformer Base Patch32"

NUM_OUTPUT_CLASSES = NUM_CLASSES


# ==================================================
# 2. BUILD MODEL
# ==================================================

def build_model(pretrained: bool = True) -> nn.Module:
    """
    Build ViT-B/32 for binary image classification.

    Args:
        pretrained:
            True: Load ImageNet-21k pretrained weights.
            False: Initialize without pretrained weights.

    Returns:
        ViT-B/32 with a two-class classification head.
    """

    model = timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=NUM_OUTPUT_CLASSES
    )

    return model


# ==================================================
# 3. MODEL-SPECIFIC IMAGE TRANSFORMS
# ==================================================

def get_transforms(model: nn.Module) -> dict:
    """
    Create image transformations for training,
    validation and testing.

    Normalization values are obtained automatically
    from the pretrained model configuration.

    Returns:
        Dictionary containing:
            train
            validation
            test
    """

    # Retrieve pretrained model configuration.

    data_config = resolve_model_data_config(model)

    input_size = data_config["input_size"]

    channels, height, width = input_size

    # Validate input configuration.

    if channels != 3:
        raise ValueError(
            "ViT-B/32 requires 3-channel RGB images."
        )

    if height != IMAGE_SIZE or width != IMAGE_SIZE:
        raise ValueError(
            f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} images, "
            f"received {height}x{width}."
        )

    mean = data_config["mean"]
    std = data_config["std"]

    interpolation = InterpolationMode.BICUBIC

    # ----------------------------------------------
    # Training transformations
    # ----------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize(
            (height, width),
            interpolation=interpolation
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )

    ])

    # ----------------------------------------------
    # Validation transformations
    # ----------------------------------------------

    validation_transform = transforms.Compose([

        transforms.Resize(
            (height, width),
            interpolation=interpolation
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )

    ])

    # ----------------------------------------------
    # Testing transformations
    # ----------------------------------------------

    test_transform = transforms.Compose([

        transforms.Resize(
            (height, width),
            interpolation=interpolation
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )

    ])

    return {
        "train": train_transform,
        "validation": validation_transform,
        "test": test_transform
    }


# ==================================================
# 4. MODEL INFORMATION
# ==================================================

def get_model_info() -> dict:
    """
    Return basic information about ViT-B/32.
    """

    return {

        "name": MODEL_DISPLAY_NAME,

        "architecture": MODEL_NAME,

        "parameters": "Approximately 87.5 million",

        "input_size": IMAGE_SIZE,

        "input_channels": 3,

        "num_classes": NUM_CLASSES,

        "pretrained_dataset": "ImageNet-21k"

    }
