
import torch.nn as nn

from torchvision import transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from torchvision.transforms import InterpolationMode

from config import IMAGE_SIZE, NUM_CLASSES


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

MODEL_DISPLAY_NAME = "EfficientNet-B0"

MODEL_ARCHITECTURE = "torchvision.efficientnet_b0"

NUM_OUTPUT_CLASSES = NUM_CLASSES


# ==================================================
# 2. BUILD MODEL
# ==================================================

def build_model(pretrained: bool = True) -> nn.Module:
    """
    Build EfficientNet-B0 for binary image classification.

    Args:
        pretrained:
            True: Load ImageNet-1K pretrained weights.
            False: Initialize without pretrained weights.

    Returns:
        EfficientNet-B0 with a two-class classification head.
    """

    weights = (
        EfficientNet_B0_Weights.DEFAULT
        if pretrained
        else None
    )

    model = efficientnet_b0(
        weights=weights
    )

    # Retrieve the original classifier layer.

    classifier_layer = model.classifier[1]

    # Explicitly verify the classifier type.
    # This also allows Pylance to infer in_features correctly.

    if not isinstance(classifier_layer, nn.Linear):

        raise TypeError(
            "Expected EfficientNet-B0 classifier "
            "to contain a Linear layer."
        )

    in_features: int = classifier_layer.in_features

    # Replace the original ImageNet classifier
    # with our two-class classification head.

    model.classifier[1] = nn.Linear(
        in_features,
        NUM_OUTPUT_CLASSES
    )

    return model


# ==================================================
# 3. MODEL-SPECIFIC IMAGE TRANSFORMS
# ==================================================

def get_transforms(model: nn.Module) -> dict:
    """
    Create training, validation and testing transformations.

    Uses preprocessing associated with the official
    ImageNet-1K pretrained EfficientNet weights.
    """

    # Retrieve official pretrained preprocessing settings.

    weight_transforms = (
        EfficientNet_B0_Weights.DEFAULT.transforms()
    )

    mean = weight_transforms.mean

    std = weight_transforms.std

    interpolation = weight_transforms.interpolation

    resize_size = weight_transforms.resize_size[0]

    crop_size = weight_transforms.crop_size[0]

    # ----------------------------------------------
    # Verify input dimensions
    # ----------------------------------------------

    if crop_size != IMAGE_SIZE:

        raise ValueError(
            f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} input, "
            f"received {crop_size}x{crop_size}."
        )

    if not isinstance(interpolation, InterpolationMode):

        raise TypeError(
            "Unexpected interpolation configuration."
        )

    # ----------------------------------------------
    # Training transformations
    # ----------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize(
            resize_size,
            interpolation=interpolation
        ),

        transforms.RandomCrop(
            crop_size
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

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
            resize_size,
            interpolation=interpolation
        ),

        transforms.CenterCrop(
            crop_size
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
            resize_size,
            interpolation=interpolation
        ),

        transforms.CenterCrop(
            crop_size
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
    Return basic information about EfficientNet-B0.
    """

    return {

        "name": MODEL_DISPLAY_NAME,

        "architecture": MODEL_ARCHITECTURE,

        "parameters": "Approximately 4.01 million with binary head",

        "input_size": IMAGE_SIZE,

        "input_channels": 3,

        "num_classes": NUM_CLASSES,

        "pretrained_dataset": "ImageNet-1K",

        "pretrained_weights": "IMAGENET1K_V1"

    }
