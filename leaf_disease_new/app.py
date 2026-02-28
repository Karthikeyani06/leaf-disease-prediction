import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)

# Load model once
model = load_model("C:/Users/This PC/Desktop/leaf disease/saved_model/leaf_model.h5")

class_names = [
    "Corn-Common_rust",
    "Potato-Early_blight",
    "Tomato-Bacterial_spot"
]

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def predict_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None, None

    image = cv2.resize(image, (256, 256))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0

    prediction = model.predict(image)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    return class_names[class_index], confidence


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            prediction, confidence = predict_image(filepath)
            image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )


if __name__ == "__main__":
    app.run(debug=True)