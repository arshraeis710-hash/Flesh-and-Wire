
"""FastAPI backend for Flesh and Wire.

Connects the HTML/CSS/JavaScript frontend to the existing inference engine.

Endpoints:
    GET  /api/health
    POST /api/predict?model=both|vit|efficientnet

Uploaded images are processed in memory and are not saved to disk.
"""

from __future__ import annotations

import logging
from io import BytesIO
from threading import RLock
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from core.inference import InferenceEngine, InferenceError


# ============================================================
# 1. CONFIGURATION
# ============================================================

APP_NAME = "Flesh and Wire API"
APP_VERSION = "1.0.0"

MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS = 40_000_000

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

SUPPORTED_MODELS = {
    "vit",
    "efficientnet",
    "both",
}

FRONTEND_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(APP_NAME)


# ============================================================
# 2. INITIALIZE INFERENCE ENGINE
# ============================================================

# A single engine instance keeps loaded models cached.
inference_engine = InferenceEngine()

# Serialize inference requests to avoid simultaneous access to
# the same model instances and GPU from multiple requests.
inference_lock = RLock()


# ============================================================
# 3. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=APP_NAME,
    description=(
        "Local image-origin analysis service for Flesh and Wire. "
        "Uses independently trained ViT and EfficientNet models."
    ),
    version=APP_VERSION,
)


# ============================================================
# 4. CORS CONFIGURATION
# ============================================================

# Allows the frontend served on port 5500 to communicate
# with the backend served on port 8000.

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Accept", "Content-Type"],
)


# ============================================================
# 5. VALIDATE UPLOADED IMAGE
# ============================================================

def validate_uploaded_image(
    image_bytes: bytes,
    content_type: str | None,
) -> dict[str, Any]:
    """Validate uploaded image contents before inference.

    Checks:
        - Supported MIME type, when provided.
        - Valid image encoding.
        - Supported actual image format.
        - Maximum image dimensions.
    """

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )

    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image type. Use JPG, PNG or WEBP.",
        )

    try:
        with Image.open(BytesIO(image_bytes)) as image:

            image_format = image.format
            width, height = image.size

            if image_format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format. Use JPG, PNG or WEBP.",
                )

            if width <= 0 or height <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="The uploaded image has invalid dimensions.",
                )

            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="The image dimensions are too large to process.",
                )

            # Verify image contents without keeping the image on disk.
            image.verify()

            return {
                "format": image_format,
                "width": width,
                "height": height,
            }

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file.",
        ) from exc


# ============================================================
# 6. READ UPLOADED FILE
# ============================================================

def read_upload(file: UploadFile) -> bytes:
    """Read an upload into memory while enforcing its size limit."""

    try:
        image_bytes = file.file.read(MAX_UPLOAD_SIZE + 1)

    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file.",
        ) from exc

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 20 MB upload limit.",
        )

    return image_bytes


# ============================================================
# 7. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return backend and inference-engine status."""

    with inference_lock:

        loaded_models = sorted(
            inference_engine.loaded_models.keys()
        )

        device = str(inference_engine.device)

    return {
        "status": "ok",
        "service": APP_NAME,
        "version": APP_VERSION,
        "device": device,
        "loaded_models": loaded_models,
        "supported_models": sorted(SUPPORTED_MODELS),
    }


# ============================================================
# 8. IMAGE PREDICTION ENDPOINT
# ============================================================

@app.post("/api/predict")
def predict_image(
    model: str = Query(
        default="both",
        description="Select vit, efficientnet, or both.",
    ),
    file: UploadFile = File(
        ...,
        description="Image to examine.",
    ),
) -> dict[str, Any]:

    """Process an uploaded image using the selected model."""

    # --------------------------------------------------------
    # Validate model selection
    # --------------------------------------------------------

    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=422,
            detail=(
                "Invalid model selection. Choose 'vit', "
                "'efficientnet', or 'both'."
            ),
        )

    # --------------------------------------------------------
    # Read and validate image
    # --------------------------------------------------------

    image_bytes = read_upload(file)

    validate_uploaded_image(
        image_bytes,
        file.content_type,
    )

    filename = file.filename or "uploaded-image"

    logger.info(
        "Received image '%s' (%d bytes), model=%s",
        filename,
        len(image_bytes),
        model,
    )

    # --------------------------------------------------------
    # Run inference
    # --------------------------------------------------------

    try:

        with inference_lock:

            if model == "both":

                result = inference_engine.predict_all(
                    image_bytes
                )

            else:

                result = inference_engine.predict(
                    model,
                    image_bytes,
                )

        # Add useful upload metadata to the response.
        result["source_filename"] = filename

        result["device"] = str(inference_engine.device)

        logger.info(
            "Image examination completed successfully: model=%s",
            model,
        )

        return result

    except FileNotFoundError as exc:

        logger.exception("Model checkpoint is unavailable.")

        raise HTTPException(
            status_code=503,
            detail=(
                "A trained model checkpoint is missing. "
                "Check the artifacts directory."
            ),
        ) from exc

    except InferenceError as exc:

        logger.exception("Inference engine error.")

        raise HTTPException(
            status_code=500,
            detail="The inference engine could not process the image.",
        ) from exc

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception(
            "Unexpected error while processing uploaded image."
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected image-analysis error occurred.",
        ) from exc


# ============================================================
# 9. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root() -> dict[str, str]:

    return {
        "application": APP_NAME,
        "status": "running",
        "documentation": "/docs",
        "health": "/api/health",
    }
