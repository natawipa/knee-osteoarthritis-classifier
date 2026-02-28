import os
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
import numpy as np
import tensorflow as tf
from PIL import Image


app = FastAPI()

# Load the model - use the parent directory path

# Paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

# Model is one directory up from app/
model_path_keras = PROJECT_ROOT / "trained_model.keras"
model_path_savedmodel = PROJECT_ROOT / "trained_model"

# Load the model (supports both .keras and SavedModel formats)
if model_path_keras.exists():
    model = tf.keras.models.load_model(str(model_path_keras))
    print(f"Loaded model from {model_path_keras}")
elif model_path_savedmodel.exists():
    # For SavedModel in Keras 3, use TFSMLayer
    import keras
    model = keras.layers.TFSMLayer(str(model_path_savedmodel), call_endpoint='serve')
    print(f"Loaded SavedModel from {model_path_savedmodel}")
else:
    raise FileNotFoundError(f"Model not found at {model_path_keras} or {model_path_savedmodel}")

# Image parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
class_names = ['0', '1', '2', '3', '4']

def preprocess_image(image: Image.Image):
    """Preprocess image for MobileNetV2 model"""
    image = image.convert("RGB")
    img = image.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create batch axis
    # Use MobileNetV2 preprocessing (critical!)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return img_array

@app.get("/", response_class=HTMLResponse)
async def read_root():
    return FileResponse(APP_DIR / "index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(BytesIO(contents))
    preprocessed_image = preprocess_image(image)    

    # Model Prediction
    predictions = model.predict(preprocessed_image)
    scores = tf.nn.softmax(predictions[0])

    # Get predicted class and confidence
    predicted_class = class_names[np.argmax(scores)]
    confidence = 100 * np.max(scores)

    # Prepare results
    results_mobilenet = {class_names[i]: f"{float(scores[i]):.4f}" for i in range(len(class_names))}

    return {
        "mobilenet": results_mobilenet,
        "final_prediction": {
            "class": predicted_class, 
            "confidence": f"{confidence:.2f}%"
        }
    }