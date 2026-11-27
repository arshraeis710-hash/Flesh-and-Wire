
"""Inference engine for the trained ViT and EfficientNet image detectors.

Independent of Streamlit, training and evaluation.

Example:
    from core.inference import InferenceEngine

    engine = InferenceEngine()
    engine.load_all_models()
    result = engine.predict_all("data/example.jpg")
"""

from __future__ import annotations

import importlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn

from config import CLASS_TO_IDX, MODEL_WEIGHT_PATHS


SUPPORTED_MODELS = ("vit", "efficientnet")
IDX_TO_CLASS = {index: name for name, index in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASS_TO_IDX)


class InferenceError(RuntimeError):
    """Raised when a model cannot be loaded or used for inference."""


@dataclass
class LoadedModel:
    """Objects needed to run one model without reloading it."""

    model: nn.Module
    transform: Any
    model_info: dict[str, Any]
    checkpoint_path: Path


class InferenceEngine:
    """Load and run the project's trained image-classification models.

    Models are loaded lazily and cached in this engine instance.
    """

    def __init__(
        self,
        device: str | torch.device | None = None,
    ) -> None:

        if NUM_CLASSES != 2 or set(IDX_TO_CLASS) != {0, 1}:
            raise InferenceError(
                "Expected exactly two classes with indices 0 and 1."
            )

        if device is None:
            selected_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            selected_device = torch.device(device)

        if (
            selected_device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise InferenceError(
                "CUDA was requested, but no CUDA-enabled GPU is available."
            )

        self.device = selected_device
        self.loaded_models: dict[str, LoadedModel] = {}

    # ========================================================
    # 1. MODEL VALIDATION
    # ========================================================

    @staticmethod
    def _validate_model_name(model_name: str) -> None:

        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{model_name}'. "
                f"Choose from: {', '.join(SUPPORTED_MODELS)}."
            )

    # ========================================================
    # 2. LOAD ONE TRAINED MODEL
    # ========================================================

    def load_model(self, model_name: str) -> dict[str, Any]:
        """Load one trained checkpoint and cache the model."""

        self._validate_model_name(model_name)

        # Avoid loading an already-loaded model again.
        if model_name in self.loaded_models:

            loaded = self.loaded_models[model_name]

            return {
                "model": model_name,
                "model_info": loaded.model_info,
                "checkpoint_path": str(loaded.checkpoint_path),
                "device": str(self.device),
                "already_loaded": True,
            }

        checkpoint_path = Path(
            MODEL_WEIGHT_PATHS[model_name]
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found for '{model_name}': "
                f"{checkpoint_path}"
            )

        try:
            model_module = importlib.import_module(
                f"models.{model_name}"
            )

            # Build architecture without downloading pretrained weights.
            model = model_module.build_model(pretrained=False)

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

        except Exception as exc:
            raise InferenceError(
                f"Could not initialize '{model_name}' or read "
                f"its checkpoint: {exc}"
            ) from exc

        if not isinstance(checkpoint, dict):
            raise InferenceError(
                f"Invalid checkpoint for '{model_name}'."
            )

        if checkpoint.get("model_name") != model_name:
            raise InferenceError(
                f"Checkpoint model name does not match '{model_name}'."
            )

        if checkpoint.get("class_to_idx") != CLASS_TO_IDX:
            raise InferenceError(
                f"Class mapping mismatch in '{model_name}' checkpoint."
            )

        state_dict = checkpoint.get("model_state_dict")

        if not isinstance(state_dict, dict):
            raise InferenceError(
                f"Invalid model_state_dict in '{model_name}' checkpoint."
            )

        try:
            model.load_state_dict(state_dict, strict=True)

            model = model.to(self.device)
            model.eval()

            # Reuse the architecture-specific test preprocessing.
            transforms = model_module.get_transforms(model)

            if (
                not isinstance(transforms, dict)
                or "test" not in transforms
            ):
                raise InferenceError(
                    f"models.{model_name}.get_transforms() must "
                    "return a dictionary containing 'test'."
                )

            test_transform = transforms["test"]

            if not callable(test_transform):
                raise InferenceError(
                    f"The test transform for '{model_name}' "
                    "is not callable."
                )

        except Exception as exc:

            if isinstance(exc, InferenceError):
                raise

            raise InferenceError(
                f"Could not prepare '{model_name}' for inference: {exc}"
            ) from exc

        raw_model_info = checkpoint.get("model_info")

        if isinstance(raw_model_info, dict):
            model_info = raw_model_info
        else:
            fallback_info = model_module.get_model_info()
            model_info = (
                fallback_info
                if isinstance(fallback_info, dict)
                else {}
            )

        self.loaded_models[model_name] = LoadedModel(
            model=model,
            transform=test_transform,
            model_info=model_info,
            checkpoint_path=checkpoint_path,
        )

        return {
            "model": model_name,
            "model_info": model_info,
            "checkpoint_path": str(checkpoint_path),
            "device": str(self.device),
            "already_loaded": False,
        }

    # ========================================================
    # 3. LOAD BOTH MODELS
    # ========================================================

    def load_all_models(self) -> dict[str, dict[str, Any]]:
        """Load and cache ViT and EfficientNet."""

        return {
            model_name: self.load_model(model_name)
            for model_name in SUPPORTED_MODELS
        }

    # ========================================================
    # 4. DECODE INPUT IMAGE
    # ========================================================

    @staticmethod
    def _decode_image(
        image_input: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Accept a path, PIL image, bytes or seekable file object."""

        try:

            if isinstance(image_input, Image.Image):

                source_format = image_input.format
                rgb_image = image_input.copy().convert("RGB")

            elif isinstance(image_input, (str, Path)):

                image_path = Path(image_input)

                with Image.open(image_path) as opened_image:

                    source_format = opened_image.format
                    opened_image.load()
                    rgb_image = opened_image.convert("RGB")

            elif isinstance(image_input, (bytes, bytearray)):

                with Image.open(
                    io.BytesIO(bytes(image_input))
                ) as opened_image:

                    source_format = opened_image.format
                    opened_image.load()
                    rgb_image = opened_image.convert("RGB")

            elif hasattr(image_input, "read"):

                file_object = cast(BinaryIO, image_input)
                original_position: int | None = None

                try:

                    if hasattr(file_object, "tell"):
                        original_position = file_object.tell()

                    if hasattr(file_object, "seek"):
                        file_object.seek(0)

                    with Image.open(file_object) as opened_image:

                        source_format = opened_image.format
                        opened_image.load()
                        rgb_image = opened_image.convert("RGB")

                finally:

                    if (
                        original_position is not None
                        and hasattr(file_object, "seek")
                    ):
                        file_object.seek(original_position)

            else:

                raise TypeError(
                    "Image input must be a path, PIL image, "
                    "bytes or seekable binary file."
                )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as exc:

            raise ValueError(
                "Could not read the supplied image. "
                "Please provide a valid image."
            ) from exc

        width, height = rgb_image.size

        if width < 1 or height < 1:
            raise ValueError(
                "The supplied image has invalid dimensions."
            )

        image_info = {
            "width": width,
            "height": height,
            "format": source_format or "Unknown",
            "color_mode": "RGB",
        }

        return rgb_image, image_info

    # ========================================================
    # 5. RUN ONE MODEL
    # ========================================================

    def _run_loaded_model(
        self,
        model_name: str,
        image: Image.Image,
    ) -> dict[str, Any]:
        """Preprocess and run an image through one cached model."""

        if model_name not in self.loaded_models:
            self.load_model(model_name)

        loaded = self.loaded_models[model_name]

        # Architecture-specific image preprocessing.
        preprocessing_start = time.perf_counter()

        image_tensor = loaded.transform(image)

        preprocessing_ms = (
            time.perf_counter() - preprocessing_start
        ) * 1000.0

        if not isinstance(image_tensor, torch.Tensor):
            raise InferenceError(
                f"The transform for '{model_name}' "
                "did not return a tensor."
            )

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        if (
            image_tensor.ndim != 4
            or image_tensor.shape[0] != 1
        ):
            raise InferenceError(
                f"Invalid input tensor shape for '{model_name}': "
                f"{tuple(image_tensor.shape)}"
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        inference_start = time.perf_counter()

        try:

            with torch.inference_mode():

                model_input = image_tensor.to(
                    self.device,
                    non_blocking=(self.device.type == "cuda"),
                )

                logits = loaded.model(model_input)

                if (
                    logits.ndim != 2
                    or logits.shape != (1, NUM_CLASSES)
                ):
                    raise InferenceError(
                        f"Unexpected output shape from '{model_name}': "
                        f"{tuple(logits.shape)}"
                    )

                if not bool(torch.isfinite(logits).all().item()):
                    raise InferenceError(
                        f"Model '{model_name}' produced "
                        "non-finite logits."
                    )

                probabilities_tensor = torch.softmax(
                    logits.float(),
                    dim=1,
                )[0]

                probabilities = (
                    probabilities_tensor.detach().cpu().tolist()
                )

                predicted_class = int(
                    torch.argmax(probabilities_tensor).item()
                )

                confidence = float(
                    probabilities[predicted_class]
                )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        except InferenceError:
            raise

        except Exception as exc:
            raise InferenceError(
                f"Inference failed for '{model_name}': {exc}"
            ) from exc

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000.0

        model_total_ms = preprocessing_ms + inference_ms

        probability_map = {
            IDX_TO_CLASS[index]: float(probabilities[index])
            for index in range(NUM_CLASSES)
        }

        return {
            "model": model_name,
            "prediction": IDX_TO_CLASS[predicted_class],
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": probability_map,
            "timing_ms": {
                "preprocessing": preprocessing_ms,
                "inference": inference_ms,
                "model_total": model_total_ms,
            },
            "device": str(self.device),
        }

    # ========================================================
    # 6. PREDICT USING ONE MODEL
    # ========================================================

    def predict(
        self,
        model_name: str,
        image_input: Any,
    ) -> dict[str, Any]:
        """Predict an image using ViT or EfficientNet."""

        self._validate_model_name(model_name)

        if model_name not in self.loaded_models:
            self.load_model(model_name)

        total_start = time.perf_counter()

        image_load_start = time.perf_counter()

        image, image_info = self._decode_image(image_input)

        image_loading_ms = (
            time.perf_counter() - image_load_start
        ) * 1000.0

        result = self._run_loaded_model(
            model_name,
            image,
        )

        result["image"] = image_info

        result["timing_ms"]["image_loading"] = image_loading_ms

        result["timing_ms"]["total"] = (
            time.perf_counter() - total_start
        ) * 1000.0

        return result

    # ========================================================
    # 7. PREDICT USING BOTH MODELS
    # ========================================================

    def predict_all(
        self,
        image_input: Any,
    ) -> dict[str, Any]:
        """Run both models independently on the same image."""

        # Ensure both models are loaded before prediction.
        self.load_all_models()

        total_start = time.perf_counter()

        image_load_start = time.perf_counter()

        image, image_info = self._decode_image(image_input)

        image_loading_ms = (
            time.perf_counter() - image_load_start
        ) * 1000.0

        combined_preprocessing_ms = 0.0
        combined_inference_ms = 0.0

        model_results: dict[str, dict[str, Any]] = {}

        for model_name in SUPPORTED_MODELS:

            result = self._run_loaded_model(
                model_name,
                image,
            )

            model_results[model_name] = result

            combined_preprocessing_ms += (
                result["timing_ms"]["preprocessing"]
            )

            combined_inference_ms += (
                result["timing_ms"]["inference"]
            )

        vit_prediction = model_results["vit"]["prediction"]

        efficientnet_prediction = (
            model_results["efficientnet"]["prediction"]
        )

        models_agree = (
            vit_prediction == efficientnet_prediction
        )

        return {
            "image": image_info,

            "models": model_results,

            "agreement": {
                "models_agree": models_agree,
                "status": "agree" if models_agree else "disagree",
                "prediction": vit_prediction if models_agree else None,
            },

            "timing_ms": {
                "image_loading": image_loading_ms,
                "combined_preprocessing": combined_preprocessing_ms,
                "combined_inference": combined_inference_ms,
                "total": (
                    time.perf_counter() - total_start
                ) * 1000.0,
            },

            "note": (
                "Each model makes an independent prediction. "
                "Confidence values are softmax scores, not calibrated "
                "probabilities. Agreement between models does not prove "
                "that an image is authentic or AI-generated."
            ),

            "device": str(self.device),
        }
