
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load saved model
model = load_model("saved_model/leaf_model.h5")

# Class labels (MUST match training order)
class_names = [
    "Corn-Common_rust",
    "Potato-Early_blight",
    "Tomato-Bacterial_spot"
]

def predict_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        print("❌ Error: Image not found or incorrect path.")
        return None, None

    image = cv2.resize(image, (256, 256))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0

    prediction = model.predict(image)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    return class_index, confidence


# 🔥 WAIT FOR USER INPUT
while True:
    print("\nEnter full image path (or type 'exit' to quit):")
    image_path = input(">>> ")

    if image_path.lower() == "exit":
        print("Exiting program...")
        break

    result, confidence = predict_image(image_path)

    if result is not None:
        print("\n✅ Predicted Disease:", class_names[result])
        print("🔥 Confidence: {:.2f}%".format(confidence))
