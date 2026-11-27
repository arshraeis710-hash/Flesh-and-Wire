
# Flesh & Wire — Frontend

The frontend of **Flesh and Wire**, a deep-learning-based AI image-origin classification application.

This interface provides a visual environment for uploading images, selecting trained classification models, initiating examinations, and viewing their prediction results.

It is built using HTML5, CSS3, and vanilla JavaScript, with inference handled separately by the Python FastAPI backend.

## Interface Features

- Image upload through file selection and drag-and-drop.
- Image preview before examination.
- Support for JPEG, PNG, and WEBP images.
- Maximum upload size of 20 MB.
- Independent ViT-B/32 examination.
- Independent EfficientNet-B0 examination.
- Dual-model examination.
- Model prediction and confidence display.
- Classification probability visualizations.
- Backend connection status.
- Responsive layout.

## Design

The visual identity of Flesh and Wire uses a monochromatic survival-horror-inspired aesthetic.

The interface incorporates:

- Deep charcoal and graphite surfaces.
- Translucent interface panels.
- Silver and off-white typography.
- Restrained monochromatic accents.
- A custom abandoned research facility and investigation-room background.

## Directory Structure

```text
ui/
│
├── assets/
│   └── flesh_and_wire_background.png
│
├── css/
│   └── main.css
│
├── js/
│   └── app.js
│
├── index.html
└── README.md
```

## Running the Frontend

The complete application requires both the frontend server and the FastAPI backend.

### Recommended Method

Run the project launcher from the project root:

```text
start_flesh_and_wire.bat
```

The launcher starts both services and opens the application in the default browser.

### Manual Method

Start the backend from the project root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a separate terminal:

```powershell
python -m http.server 5500 --directory ui --bind 127.0.0.1
```

Open:

http://127.0.0.1:5500

## Backend Integration

The frontend communicates with the FastAPI backend at:

```text
http://127.0.0.1:8000
```

### Health Check

```http
GET /api/health
```

Used to retrieve the backend and inference-engine status.

### Image Prediction

```http
POST /api/predict?model=both
```

The image is submitted as multipart form data using the field name:

```text
file
```

Supported model selections:

| Selection | Behaviour |
|---|---|
| `vit` | Runs Vision Transformer |
| `efficientnet` | Runs EfficientNet-B0 |
| `both` | Runs both models independently |

The frontend displays the prediction results returned by the backend.

## Separation of Responsibilities

The frontend is responsible for:

- User interaction.
- Image selection and preview.
- Model selection.
- API communication.
- Prediction result presentation.

It does not load neural-network checkpoints or perform image classification directly.

All model loading and inference operations are handled by the Python backend.

## Important Notes

- The FastAPI backend must be running before examinations can be performed.
- Both trained model checkpoints are required for dual-model examination.
- The frontend uses a local API address configured in `js/app.js`.
- Uploaded images are processed by the backend; the application does not require a separate image database.
- The interface is designed for local academic and experimental use.
