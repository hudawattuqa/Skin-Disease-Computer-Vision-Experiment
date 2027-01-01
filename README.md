# DermaVision — Skin Disease Classification

**Deep Learning-Based Skin Disease Classification Using Convolutional Neural Networks, Transfer Learning, and Vision Transformers**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Image%20Classification-green)
![Purpose](https://img.shields.io/badge/Purpose-Academic%20Research-blueviolet)

## Overview

**DermaVision** is a deep learning-based web application designed to classify skin disease images into eight different categories.

This project was developed as a final project for a Computer Vision course. It explores various deep learning approaches, including custom Convolutional Neural Networks (CNNs), Transfer Learning, Vision Transformers (ViTs), and dermatology-specific foundation models.

The project covers the complete machine learning workflow, from exploratory data analysis and dataset preprocessing to model development, performance evaluation, and application implementation.

The final application integrates the best-performing model, **PanDerm Base**, through an interactive Streamlit interface.

## Application Features

- Skin disease image classification.
- Image upload through a web-based interface.
- Automatic image preprocessing.
- Prediction using a fine-tuned dermatology foundation model.
- Classification into eight skin disease categories.
- Interactive and user-friendly Streamlit interface.
- Local model inference.

## Skin Disease Categories

| No. | Category |
|---|---|
| 1 | Acne |
| 2 | Actinic Keratosis |
| 3 | Eczema |
| 4 | Psoriasis |
| 5 | Skin Cancer |
| 6 | Tinea |
| 7 | Vitiligo |
| 8 | Warts |

## Project Workflow

```mermaid
flowchart TD
    A[Original Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Deduplication]
    C --> D[Class Selection]
    D --> E[Image Preprocessing]
    E --> F[Train Validation Test Split]
    F --> G[Model Experiments]
    G --> H[Model Evaluation]
    H --> I[Best Model Selection]
    I --> J[DermaVision Application]
```

## Dataset

The original dataset contains 15,444 images distributed across 22 skin disease categories.

Following exploratory data analysis, duplicate detection, data cleaning, and class selection, a total of 6,451 images from eight selected categories were used for the classification experiments.

### Dataset Distribution

| Skin Disease | Number of Images |
|---|---:|
| Acne | 647 |
| Actinic Keratosis | 801 |
| Eczema | 1,042 |
| Psoriasis | 875 |
| Skin Cancer | 750 |
| Tinea | 983 |
| Vitiligo | 738 |
| Warts | 615 |
| **Total** | **6,451** |

### Dataset Splitting

| Subset | Images | Proportion |
|---|---:|---:|
| Training | 4,515 | 70% |
| Validation | 968 | 15% |
| Testing | 968 | 15% |
| **Total** | **6,451** | **100%** |

A fixed stratified dataset split was used to maintain consistent evaluation across model experiments.

## Model Development

A total of 12 experiments were conducted to investigate different deep learning architectures and training strategies.

| Experiment | Approach |
|---|---|
| Experiment 1–6 | Custom Convolutional Neural Networks (CNNs) |
| Experiment 7–8 | EfficientNetB0 Transfer Learning |
| Experiment 9 | SCIN and EfficientNet-based approach |
| Experiment 10 | Derm Foundation |
| Experiment 11 | Vision Transformer (ViT) |
| Experiment 12 | PanDerm Base |

The experiments investigate different approaches to feature learning, transfer learning, fine-tuning, and dermatology-specific visual representations.

## Model Performance

Selected experimental results:

| Experiment | Model | Test Accuracy | Test Macro F1-Score |
|---|---|---:|---:|
| Experiment 8 | EfficientNetB0 | 77.79% | 78.61% |
| Experiment 11 | Vision Transformer | 79.13% | 79.85% |
| **Experiment 12** | **PanDerm Base** | **83.68%** | **84.35%** |

### Best Performing Model

**PanDerm Base — Experiment 12**

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 83.68% |
| Test Macro F1-Score | 84.35% |
| Correct Predictions | 810 / 968 |
| Best Validation Macro F1-Score | 85.26% |
| Input Image Size | 224 × 224 |
| Number of Classes | 8 |

PanDerm Base was selected as the final model for DermaVision based on its classification performance.

## Application Architecture

```mermaid
flowchart LR
    A[Uploaded Image] --> B[Image Preprocessing]
    B --> C[PanDerm Backbone]
    C --> D[Classification Head]
    D --> E[Class Prediction]
    E --> F[Streamlit Interface]
```

The application processes an uploaded skin image, extracts visual features using the PanDerm backbone, and generates a classification result through the trained classification head.

## Repository Structure

```text
Skin-Disease-Computer-Vision-Experiment/
│
├── .streamlit/
├── assets/
├── EDA & All Experiments Notebook/
├── tests/
│
├── vendor/
│   └── README.md
│
├── weights/
│   └── README.md
│
├── app.py
├── check_checkpoint.py
├── cli_predict.py
├── inference_engine.py
├── setup_panderm.py
├── requirements.txt
└── README.md
```

| File / Directory | Description |
|---|---|
| `.streamlit/` | Streamlit application configuration |
| `assets/` | Application assets |
| `EDA & All Experiments Notebook/` | Exploratory data analysis and model experiment notebooks |
| `tests/` | Application testing files |
| `vendor/` | Third-party model dependencies |
| `weights/` | Trained model checkpoint directory |
| `app.py` | Main Streamlit application |
| `inference_engine.py` | Model loading and prediction pipeline |
| `cli_predict.py` | Command-line prediction utility |
| `check_checkpoint.py` | Model checkpoint verification |
| `setup_panderm.py` | PanDerm source code setup |
| `requirements.txt` | Required Python dependencies |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/hudawattuqa/Skin-Disease-Computer-Vision-Experiment.git
```

Navigate to the project directory:

```bash
cd Skin-Disease-Computer-Vision-Experiment
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up PanDerm

```bash
python setup_panderm.py
```

For additional information, see the [Vendor Documentation](vendor/README.md).

### 5. Prepare the Model Checkpoint

The application requires the following trained model checkpoint:

```text
weights/ft_best_state.pt
```

The fine-tuned checkpoint is not publicly distributed due to the licensing restrictions of the original PanDerm model.

An authorized checkpoint must be available before running model inference.

For additional information, see the [Model Weights Documentation](weights/README.md).

### 6. Verify the Model Checkpoint

```bash
python check_checkpoint.py
```

### 7. Run DermaVision

```bash
streamlit run app.py
```

Open the application in your browser using the local address displayed in the terminal, typically:

```text
http://localhost:8501
```

## How to Use DermaVision

1. Launch the Streamlit application.
2. Upload an image of a skin condition.
3. Allow the application to preprocess the uploaded image.
4. Perform classification using the trained PanDerm model.
5. View the predicted skin disease category and available prediction information.

The application is intended to demonstrate the implementation of deep learning for dermatological image classification.

## Application Preview

Screenshots of the DermaVision application will be provided in this section.

## Video Demonstration

A video demonstration of DermaVision will be provided as part of the Computer Vision course submission.

## Technologies Used

- Python
- PyTorch
- TensorFlow / Keras
- Streamlit
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Pillow
- Convolutional Neural Networks
- Transfer Learning
- Vision Transformers
- PanDerm Foundation Model

## Academic Purpose

This repository was developed exclusively for academic and educational purposes as a final project for a Computer Vision course.

The main objectives of this project are to:

- Apply computer vision techniques to dermatological image classification.
- Understand the importance of dataset quality and preprocessing.
- Investigate different deep learning architectures.
- Compare model performance using consistent evaluation procedures.
- Explore dermatology-specific foundation models.
- Implement a trained deep learning model in an interactive application.

## License and Third-Party Attribution

This project incorporates PanDerm as a third-party foundation model.

The original PanDerm model and associated code are released under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0)** and are intended for non-commercial academic research with proper attribution.

- Original PanDerm repository: [SiyuanYan1/PanDerm](https://github.com/SiyuanYan1/PanDerm)
- Original license: [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

All credit for the original PanDerm model, architecture, pretrained weights, and associated source code belongs to its respective authors and contributors.

The fine-tuned PanDerm checkpoint is not publicly distributed through this repository.

DermaVision is an independent academic project and is not officially affiliated with the PanDerm authors.

## Medical Disclaimer

DermaVision is an academic computer vision project and is not a clinically validated medical device.

The classification results are intended for educational and research purposes only. They must not be used as a substitute for professional medical diagnosis, treatment, or consultation.

## Acknowledgements

Special thanks to the Computer Vision course lecturer, the dataset providers, the PanDerm research team, and the open-source community for their contributions to the development of this project.

---

**DermaVision — Computer Vision Final Project**

Developed for non-commercial academic and educational purposes.
