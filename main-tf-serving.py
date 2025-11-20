from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import requests

app = FastAPI(title="Potato Disease - TF Serving")

# Autorise ton frontend React
origins = ["http://localhost", "http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Endpoint TensorFlow Serving (ne change pas si tu lances avec docker plus bas)
endpoint = "http://localhost:8501/v1/models/potatoes_model:predict"

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

@app.get("/ping")
async def ping():
    return {"message": "Hello, I am alive - TF Serving mode"}

def read_file_as_image(data: bytes) -> np.ndarray:
    image = Image.open(BytesIO(data)).convert("RGB")        # sécurité RGB
    image = image.resize((256, 256))                        # taille attendue par ton modèle
    return np.array(image)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Vérifie que c'est bien une image
    if not file.content_type.startswith("image/"):
        return {"error": "Fichier envoyé n'est pas une image"}

    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)  # shape (1, 256, 256, 3)

    # Préparation du payload pour TF Serving
    json_data = {
        "instances": img_batch.tolist()
    }

    try:
        response = requests.post(endpoint, json=json_data)
        response.raise_for_status()  # lève une erreur si 4xx/5xx
    except requests.exceptions.RequestException as e:
        return {"error": "TensorFlow Serving non joignable", "details": str(e)}

    predictions = response.json()["predictions"][0]
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = float(np.max(predictions))

    return {
        "class": predicted_class,
        "confidence": round(confidence, 4)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)