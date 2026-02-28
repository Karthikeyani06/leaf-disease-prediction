import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import img_to_array

def convert_image_to_array(image_path):
    image = cv2.imread(image_path)
    if image is not None:
        image = cv2.resize(image, (256, 256))
        return img_to_array(image)
    return None


def load_dataset(path):
    image_list = []
    label_list = []

    root_dir = os.listdir(path)
    temp = -1

    for directory in root_dir:
        folder_path = os.path.join(path, directory)

        if os.path.isdir(folder_path):
            temp += 1
            plant_image_list = os.listdir(folder_path)

            for file in plant_image_list:
                image_path = os.path.join(folder_path, file)
                image_array = convert_image_to_array(image_path)

                if image_array is not None:
                    image_list.append(image_array)
                    label_list.append(temp)

    return np.array(image_list), np.array(label_list)
