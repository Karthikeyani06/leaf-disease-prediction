from datasetload import load_dataset
from model import build_model
from sklearn.model_selection import train_test_split
import numpy as np

path = "C:/Users/This PC/Desktop/leaf disease/Plant_images"

X, y = load_dataset(path)

X = X / 255.0


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = build_model(num_classes=3)


model.fit(X_train, y_train, epochs=10, batch_size=32)


model.save("saved_model/leaf_model.keras")

print("Model saved successfully.")


