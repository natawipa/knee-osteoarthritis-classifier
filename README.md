# Knee Osteoarthritis Classification

**AI-powered knee osteoarthritis severity classification system using MobileNetV2 deep learning model.** Upload X-ray images to get automated OA grading (0-4) through a clean FastAPI web interface.

## Overview

This project implements an end-to-end machine learning solution for classifying knee osteoarthritis severity from X-ray images. The system uses transfer learning with a pre-trained MobileNetV2 model to achieve accurate classification across 5 severity grades (0-4).

## Dataset

The model is trained on the **Knee Osteoarthritis Dataset with Severity** from Kaggle:

- **Source**: [https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)
- **Classes**: 5 severity grades (0 = Normal, 1 = Minimal, 2 = Mild, 3 = Moderate, 4 = Severe)
- **Format**: PNG X-ray images organized by severity grade
- **Split**: Training, validation, and test sets included

## Features

- **Deep Learning Model**: MobileNetV2 with transfer learning from ImageNet
- **Web Interface**: Clean, responsive FastAPI web application
- **Real-time Prediction**: Upload images and get instant OA severity classification
- **Medical Context**: Clinically relevant grading system (0-4 severity scale)
- **Production Ready**: Containerizable with proper error handling

## Project Structure

```
knee-osteoarthritis-classifier/
├─ app/
│  ├─ index.html          # Web interface
│  └─ main.py            # FastAPI application
├─ data/                 # Dataset (excluded from repo)
│  ├─ train/            # Training images by grade (0-4)
│  ├─ val/              # Validation images
│  ├─ test/             # Test images
│  └─ auto_test/        # Additional test set
├─ trained_model/        # SavedModel format
├─ trained_model.keras   # Main model file
├─ train.py             # Model training script
├─ graph.py             # Dataset visualization
├─ requirements.txt     # Python dependencies
└─ README.md
```

## Setup

### Prerequisites

- Python 3.8+
- Git

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/natawipa/knee-osteoarthritis-classifier.git
   cd knee-osteoarthritis-classifier
   ```

2. **Create and activate virtual environment**
   - **macOS/Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     py -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Setup (Optional - only for training)

If you want to retrain the model, download the dataset:

1. Visit: [Knee Osteoarthritis Dataset](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)
2. Download and extract to `./data/` folder
3. Ensure your data structure matches the project structure above

## Usage

### Running the Web Application

From the project root directory:

```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Then open: **http://localhost:8000**

### Making Predictions

1. Open the web interface
2. Upload a knee X-ray image (PNG/JPG format)
3. Click "Predict" to get severity classification
4. View results with confidence scores for each grade

### Training the Model (Optional)

To retrain with your own data:

```bash
python train.py
```

## Model Performance

- **Architecture**: MobileNetV2 with transfer learning
- **Input Size**: 224x224 RGB images
- **Classes**: 5 (Grades 0-4)
- **Training**: Improved convergence with proper preprocessing
- **Accuracy**: Significant improvement over baseline approaches

## API Documentation

Once running, view the interactive API docs at:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Medical Disclaimer

⚠️ **Important**: This tool is for research and educational purposes only. It should not be used for actual medical diagnosis. Always consult with qualified healthcare professionals for medical advice and diagnosis.

## Interpreting results

The app returns two parts:

1. A probability table for grades 0–4 (softmax scores).
2. A final prediction (highest probability) with confidence.

Grade meanings:

- Grade 0: Healthy knee image.
- Grade 1: Doubtful joint narrowing with possible osteophytic lipping.
- Grade 2: Definite osteophytes and possible joint space narrowing.
- Grade 3: Multiple osteophytes, definite joint space narrowing, mild sclerosis.
- Grade 4: Large osteophytes, significant joint narrowing, severe sclerosis.

Interpretation tips:

- If the top two probabilities are close, treat the result as uncertain.
- Use the prediction as decision support, not a clinical diagnosis.
