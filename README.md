
# FLESH & WIRE
### Image Origin Laboratory

**Flesh and Wire** is a machine-learning-based image classification project designed to investigate whether an image resembles an original photograph or an AI-generated image.

The project implements two independently trained deep-learning architectures — Vision Transformer (ViT-B/32) and EfficientNet-B0 — to compare their classification performance, computational requirements, and detection behaviour across different image generators.

It combines an independently developed inference engine, a FastAPI backend, and a custom HTML/CSS/JavaScript frontend into a single image-analysis application.

> An image can be examined. Its origin cannot always be established with certainty.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Models](#models)
- [Dataset](#dataset)
- [Experimental Results](#experimental-results)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Training and Evaluation](#training-and-evaluation)
- [API Endpoints](#api-endpoints)
- [Limitations](#limitations)
- [Technology Stack](#technology-stack)
- [Licensing and Attribution](#licensing-and-attribution)

---

## Project Overview

AI-generated images are becoming increasingly realistic, making it difficult to distinguish synthetic images from genuine photographs through visual inspection alone.

Flesh and Wire explores this problem using two different neural-network architectures.

Rather than relying on a single classifier, the project implements two independent models and provides a comparative analysis of their performance.

The application allows users to:

1. Upload an image.
2. Select ViT, EfficientNet, or both models.
3. Run independent image classification.
4. View predicted classes and model confidence scores.
5. Compare the outputs of both models.
6. Examine their performance and computational characteristics.

The application is intended for academic experimentation and educational purposes.

---

## Features

### Image Classification

- Original versus AI-generated binary classification.
- Support for JPEG, PNG and WEBP images.
- Image upload and drag-and-drop interface.
- Image preview before analysis.
- Independent predictions from both trained architectures.

### Multiple Model Support

**Vision Transformer (ViT-B/32)**
- Transformer-based image classification.
- ImageNet-21k pretrained initialization.
- Approximately 87.5 million parameters.

**EfficientNet-B0**
- Convolutional neural network.
- ImageNet-1K pretrained initialization.
- Approximately 4.01 million parameters.

### Model Comparison

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Macro and weighted metrics.
- ROC-AUC.
- Confusion matrices.
- Generator-wise detection performance.
- Inference latency and GPU memory observations.

### Custom Interface

- Original Flesh and Wire visual identity.
- Dark monochromatic survival-horror aesthetic.
- Translucent interface panels.
- Responsive HTML, CSS and JavaScript frontend.

### Independent Backend

- FastAPI-based REST API.
- Reusable Python inference engine.
- GPU acceleration through CUDA when available.
- CPU fallback when CUDA is unavailable.
- Cached model loading.
- In-memory image processing.

---

## System Architecture

The project follows a modular architecture that separates the frontend, backend, model architectures, and inference logic.

```text
                 USER
                  |
                  v
       HTML / CSS / JavaScript
                  |
                  v
              FASTAPI
                  |
                  v
          INFERENCE ENGINE
                  |
          +-------+-------+
          |               |
          v               v
       ViT-B/32      EfficientNet-B0
          |               |
          v               v
       Prediction      Prediction
          |               |
          +-------+-------+
                  |
                  v
         Structured Results
                  |
                  v
              FRONTEND
```

### Architectural Components

| Component | Responsibility |
|---|---|
| `ui/` | User interface and interactions |
| `api/` | HTTP endpoints and request handling |
| `core/inference.py` | Model loading and prediction |
| `models/` | Neural-network architectures |
| `core/train.py` | Model training |
| `core/evaluate.py` | Model evaluation |
| `core/comparison.py` | Comparative analysis |
| `config.py` | Central project configuration |
| `data/` | Raw and processed datasets |
| `artifacts/` | Trained model checkpoints |
| `reports/` | Evaluation and experiment results |

The frontend does not directly interact with the neural networks. It sends image requests to FastAPI, which communicates with the inference engine.

---

## Project Structure

```text
AI_Image_Detector/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── core/
│   ├── __init__.py
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── validate_dataset.py
│   ├── dataset.py
│   ├── smoke_test.py
│   ├── train.py
│   ├── evaluate.py
│   ├── comparison.py
│   └── inference.py
│
├── models/
│   ├── __init__.py
│   ├── vit.py
│   └── efficientnet.py
│
├── ui/
│   ├── assets/
│   ├── css/
│   ├── js/
│   ├── index.html
│   └── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│       └── tiny_genimage_v1/
│
├── artifacts/
│   ├── vit/
│   │   └── best_model.pth
│   └── efficientnet/
│       └── best_model.pth
│
├── reports/
│   ├── comparison/
│   ├── vit/
│   └── efficientnet/
│
├── config.py
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

**Note:** Dataset files, model checkpoints, virtual environments and Python cache files are kept locally and are not intended to be committed to the public source repository.

---

## Models

### 1. Vision Transformer — ViT-B/32

The Vision Transformer processes an image by dividing it into patches and applying transformer-based attention mechanisms to learn relationships between image regions.

| Property | Value |
|---|---|
| Architecture | ViT Base Patch32 |
| Model identifier | `vit_base_patch32_224.orig_in21k` |
| Pretraining dataset | ImageNet-21k |
| Input resolution | 224 × 224 |
| Input channels | 3 |
| Output classes | 2 |
| Parameters | Approximately 87.5 million |

### 2. EfficientNet-B0

EfficientNet-B0 is a convolutional neural network that uses a compound scaling approach to balance network depth, width, and input resolution.

| Property | Value |
|---|---|
| Architecture | TorchVision EfficientNet-B0 |
| Pretraining dataset | ImageNet-1K |
| Pretrained weights | IMAGENET1K_V1 |
| Input resolution | 224 × 224 |
| Input channels | 3 |
| Output classes | 2 |
| Parameters | Approximately 4.01 million |

### Classification Mapping

Both models use the same binary class mapping:

| Label | Class |
|---|---|
| 0 | Original |
| 1 | AI-generated |

The models are trained independently. Their prediction outputs are compared without automatically combining their probabilities into an ensemble.

---

## Dataset

The project uses the **Tiny-GenImage** dataset, available through Hugging Face.

Dataset source:

https://huggingface.co/datasets/TheKernel01/Tiny-GenImage

The dataset is a reduced derivative of GenImage intended for image-origin classification experiments.

### Dataset Classes

- Original images.
- AI-generated images.

AI-generated image categories in the prepared dataset include:

- ADM
- BigGAN
- GLIDE
- Midjourney
- SD15
- VQDM
- Wukong

### Prepared Dataset Statistics

The preparation pipeline removed exact duplicate images and validated the resulting dataset.

| Split | Original | AI-generated | Total |
|---|---:|---:|---:|
| Training | 12,598 | 12,600 | 25,198 |
| Validation | 1,400 | 1,400 | 2,800 |
| Test | 3,500 | 3,500 | 7,000 |
| **Total** | **17,498** | **17,500** | **34,998** |

### Dataset Validation

The prepared dataset passed the following checks:

- Missing image files: 0
- Hash mismatches: 0
- Remaining duplicate hashes: 0
- Invalid labels: 0
- Corrupt image files: 0
- Unsupported image formats: 0
- Conflicting duplicates: 0

The test split was kept separate from the training and validation processes.

### Dataset Licensing

Tiny-GenImage is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0).

Dataset attribution and licence conditions must be preserved.

This licence is separate from the licence applied to the original project source code.

---

## Experimental Results

Both models were evaluated using the same 7,000-image test dataset.

The following results were obtained from the saved final test-evaluation reports.

### Overall Performance

| Metric | ViT-B/32 | EfficientNet-B0 |
|---|---:|---:|
| Accuracy | **91.19%** | 83.97% |
| Precision | **90.75%** | 81.51% |
| Recall | **91.71%** | 87.89% |
| F1-score | **91.23%** | 84.58% |
| Macro F1-score | **91.19%** | 83.95% |
| ROC-AUC | **97.03%** | 92.07% |

Precision, recall and F1-score in this table refer to the AI-generated positive class.

### ViT-B/32 Confusion Matrix

```text
                 Predicted
              Original   AI-generated

Actual Original   3173        327
Actual AI         290        3210
```

### EfficientNet-B0 Confusion Matrix

```text
                 Predicted
              Original   AI-generated

Actual Original   2802        698
Actual AI         424        3076
```

### Generator-wise Detection

The following values represent the percentage of images correctly classified within each test-set generator category.

| Generator | ViT-B/32 | EfficientNet-B0 |
|---|---:|---:|
| Real | 90.66% | 80.06% |
| ADM | 99.00% | 74.20% |
| BigGAN | 99.20% | 99.60% |
| GLIDE | 98.60% | 98.00% |
| Midjourney | 81.40% | 86.00% |
| SD15 | 90.20% | 87.40% |
| VQDM | 83.80% | 83.20% |
| Wukong | 89.80% | 86.80% |

### Computational Observations

The final GPU evaluation reports recorded the following measurements on an NVIDIA RTX 4050 Laptop GPU.

| Measurement | ViT-B/32 | EfficientNet-B0 |
|---|---:|---:|
| Average inference time/image | 10.075 ms | 3.234 ms |
| Peak GPU memory | 0.346 GB | 0.189 GB |
| Parameters | ~87.5 M | ~4.01 M |

**Benchmark limitation:** The evaluation batch sizes were different: 4 for ViT and 16 for EfficientNet. Consequently, the latency and peak-memory measurements are indicative and should not be interpreted as a fully controlled, same-batch performance comparison.

### Interpretation

On this particular test dataset, ViT-B/32 achieved higher overall classification performance.

EfficientNet-B0 has substantially fewer parameters and recorded lower inference latency and GPU memory usage in the existing evaluations.

However, each architecture behaves differently across generator categories. Neither model should be assumed to perform equally well on every image-generation method.

---

## Installation

### Requirements

- Python 3.13 or compatible Python version.
- PyTorch.
- TorchVision.
- timm.
- Pillow.
- FastAPI.
- Uvicorn.
- python-multipart.
- A CUDA-compatible NVIDIA GPU is recommended but not mandatory.

### Tested Development Environment

| Component | Version |
|---|---|
| Python | 3.13.7 |
| PyTorch | 2.14.1+cu130 |
| TorchVision | 0.29.1+cu130 |
| timm | 1.0.31 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| NVIDIA Driver | 591.44 |

The PyTorch and TorchVision builds above represent the development environment, not a universal installation command.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI_Image_Detector
```

### Step 2: Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install PyTorch and TorchVision

Install a compatible PyTorch and TorchVision combination for your hardware.

Use the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

For CPU-only machines, install the CPU-compatible versions.

### Step 4: Install Remaining Dependencies

```powershell
python -m pip install -r requirements.txt
```

Ensure that the requirements file contains the project's dependencies, including the FastAPI server packages:

- timm
- pyarrow
- Pillow
- tqdm
- FastAPI
- Uvicorn
- python-multipart

---

## Running the Application

The application consists of two local services:

1. FastAPI backend on port 8000.
2. Static frontend server on port 5500.

### Step 1: Verify Model Checkpoints

Ensure that the following files are available:

```text
artifacts/
├── vit/
│   └── best_model.pth
└── efficientnet/
    └── best_model.pth
```

Both trained checkpoints are required for dual-model examination.

Model weights are not included in the source repository by default.

### Step 2: Start the Backend

Open the first terminal from the project root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Backend health:

http://127.0.0.1:8000/api/health

API documentation:

http://127.0.0.1:8000/docs

### Step 3: Start the Frontend

Open a second terminal from the project root:

```powershell
python -m http.server 5500 --directory ui --bind 127.0.0.1
```

Open the application:

http://127.0.0.1:5500

Keep both terminals running while using the application.

### Step 4: Perform an Examination

1. Upload an image.
2. Select ViT, EfficientNet or Dual Examination.
3. Initiate analysis.
4. View the prediction and confidence scores.
5. Review the independent results and agreement status when both models are selected.

---

## Training and Evaluation

The project includes reusable training and evaluation modules.

### Dataset Preparation

The dataset preparation scripts are available in `core/`:

```text
inspect_dataset.py
prepare_dataset.py
validate_dataset.py
```

They inspect dataset metadata, prepare the image splits, and validate the resulting files.

The processed dataset is expected under:

```text
data/processed/tiny_genimage_v1/
```

### Training ViT-B/32

Example development command:

```powershell
python -m core.train --model vit --epochs 10 --batch-size 2 --gradient-accumulation-steps 8 --num-workers 0
```

### Training EfficientNet-B0

```powershell
python -m core.train --model efficientnet --epochs 10 --batch-size 4 --gradient-accumulation-steps 4 --num-workers 0
```

### Evaluating ViT

```powershell
python -m core.evaluate --model vit --no-amp
```

### Evaluating EfficientNet

```powershell
python -m core.evaluate --model efficientnet --no-amp
```

### Comparing Both Models

```powershell
python -m core.comparison
```

The consolidated comparison report is generated at:

```text
reports/comparison/model_comparison.json
```

---

## API Endpoints

The FastAPI backend exposes the following endpoints.

### Health Check

```http
GET /api/health
```

Returns:

- Backend status.
- Application version.
- Inference device.
- Loaded model names.
- Supported model selections.

### Image Prediction

```http
POST /api/predict?model=both
```

Accepts a multipart image upload.

Supported model selections:

| Parameter | Behaviour |
|---|---|
| `vit` | Runs ViT-B/32 |
| `efficientnet` | Runs EfficientNet-B0 |
| `both` | Runs both models independently |

The response contains model predictions, confidence scores, class probabilities, timing measurements, and agreement information when both models are used.

---

## Limitations

Flesh and Wire is an experimental image-origin classification system.

Its predictions must be interpreted carefully.

1. The models were trained and evaluated using a specific dataset and its included generation methods.
2. Performance on unknown or newer image generators may differ considerably.
3. Image compression, resizing, editing, and other post-processing operations may affect classification.
4. Model confidence values are softmax scores, not calibrated probabilities.
5. Agreement between two models does not prove that an image is genuine or AI-generated.
6. A classification error is possible even when the model reports high confidence.
7. The experimental results do not establish reliable forensic provenance or image authenticity.

The system should not be used as standalone evidence for moderation, attribution, legal decisions, academic misconduct investigations, or other high-impact decisions.

---

## Technology Stack

### Machine Learning
- Python
- PyTorch
- TorchVision
- timm
- ViT-B/32
- EfficientNet-B0

### Data Processing
- Pillow
- PyArrow
- Pandas (where required by the data-preparation workflow)
- Python CSV and JSON utilities

### Backend
- FastAPI
- Uvicorn
- python-multipart

### Frontend
- HTML5
- CSS3
- Vanilla JavaScript

### Hardware Acceleration
- NVIDIA CUDA
- Mixed precision during training where enabled

---

## Licensing and Attribution

### Original Project Source Code

The original source code of Flesh and Wire is distributed under the MIT License, subject to the scope stated in the repository's `LICENSE` file.

### Dataset

Tiny-GenImage:

https://huggingface.co/datasets/TheKernel01/Tiny-GenImage

The dataset is distributed under CC BY-NC-SA 4.0.

Dataset attribution and non-commercial/share-alike conditions must be respected.

### Third-Party Models and Dependencies

Pretrained model weights, software dependencies, and other third-party resources may have separate licences and conditions.

The project's MIT License does not override those terms.

Check the applicable licences before redistributing trained checkpoints or other third-party assets.

---

## Acknowledgement

Flesh and Wire was developed as an academic machine-learning project to investigate the differences between transformer-based and convolutional approaches to AI-generated image classification.

**FLESH & WIRE — IMAGE ORIGIN LABORATORY**

*Examine the visible. Investigate the origin.*
