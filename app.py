from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model
from tensorflow.keras.backend import clear_session
import logging

# Initialize FastAPI app
app = FastAPI()

# Logging
logging.basicConfig(level=logging.INFO)

# Load the model once
MODEL_PATH = "final_model_11_05.h5"

CLASS_LABELS = {
    0: "glioma",
    1: "meningioma",
    2: "notumor",
    3: "pituitary"
}
# ✅ Detected 4 classes: {'glioma': 0, 'meningioma': 1, 'notumor': 2, 'pituitary': 3}

try:
    clear_session()  # Clean any previous TF graph
    model = load_model(MODEL_PATH)
    logging.info("Model loaded successfully.")
except Exception as e:
    logging.error(f"Failed to load model: {e}")
    raise RuntimeError(f"Model loading failed: {e}")

# ----------- Helper Functions -----------

def get_cv2_image_from_base64_string(b64str: str) -> np.ndarray:
    """Convert base64 string to OpenCV image."""
    try:
        if ',' in b64str:
            b64str = b64str.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(b64str), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Decoding base64 failed, resulting image is None.")
        return img
    except Exception as e:
        raise ValueError(f"Invalid base64 image: {e}")

def preprocess_image(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (224, 224))  # <- update this
    image = image.astype("float32") / 255.0
    return np.expand_dims(image, axis=0)

# ----------- Request Schema -----------

class ImageData(BaseModel):
    image: str  # base64 image string

# ----------- Routes -----------

@app.get("/home")
def home():
    return {"message": "Brain Tumor Detection API is live."}

@app.post("/predict")
async def predict(data: ImageData):
    try:
        # Convert base64 to image
        image = get_cv2_image_from_base64_string(data.image)

        # Preprocess
        preprocessed = preprocess_image(image)

        # Predict
        prediction = model.predict(preprocessed)
        predicted_class_idx = int(np.argmax(prediction, axis=1)[0])
        predicted_class_label = CLASS_LABELS.get(predicted_class_idx, "unknown")
        confidence = float(np.max(prediction))  # max probability

        # Determine tumor status
        if predicted_class_label == "no_tumor":
            tumor_status = "No brain tumor detected."
        else:
            tumor_status = f"Brain tumor detected: {predicted_class_label}."

        result = {
            "tumor_status": tumor_status,
            "predicted_class": predicted_class_label,
            "predicted_class_index": predicted_class_idx,
            "confidence": round(confidence, 4),
            "all_class_probabilities": [round(float(p), 4) for p in prediction.tolist()[0]]
        }

        return result

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

# ----------- Run Uvicorn Server -----------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)
