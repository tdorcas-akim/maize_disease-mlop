import os
import json
import shutil
import uuid
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
ALLOWED_EXT = (".jpg", ".jpeg", ".png", ".bmp")   #can read


def load_class_names(path="models/class_names.json"):
    # reads the class names saved from Colab
    with open(path) as f:
        return json.load(f)


def load_dataset(folder, class_names, shuffle=False):
    # loads the images from a folder into a tf.data.Dataset
    return tf.keras.utils.image_dataset_from_directory(
        folder,
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=shuffle,
        seed=42)


def get_class_weights(folder, class_names):
    #classes with fewer images get a higher weight, so the model doesn't ignore them
    counts = []
    for c in class_names:
        class_folder = os.path.join(folder, c)
        files = [f for f in os.listdir(class_folder)
                 if f.lower().endswith(ALLOWED_EXT)]
        counts.append(max(len(files), 1))      #avoid division by zero if a class has no images
    total = sum(counts)
    weights = {}
    for i, n in enumerate(counts):
        weights[i] = total / (len(class_names) * n)
    return weights


def prepare_image(image):
    #takes a PIL image, converts it to RGB, resizes it, and returns a 4D array ready for prediction
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.array(image, dtype="float32")
    return np.expand_dims(array, axis=0)   # shape: (1, 224, 224, 3)


#the following functions are used by the web app to manage new photos uploaded by users

def is_valid_image(path):
    #true if the file is a valid image that can be opened by PIL
    if not path.lower().endswith(ALLOWED_EXT):
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def add_new_photos(new_data_dir, train_dir, class_names):
    #moves new photos from the "new data" folder into the training folder, renaming them to avoid overwriting
    added = {}
    for c in class_names:
        source = os.path.join(new_data_dir, c)
        if not os.path.isdir(source):
            continue                     #skip if the class folder doesn't exist in the new data folder
        target = os.path.join(train_dir, c)
        os.makedirs(target, exist_ok=True)
        count = 0
        for name in os.listdir(source):
            path = os.path.join(source, name)
            if is_valid_image(path):
                #rename the file to avoid overwriting existing files
                new_name = uuid.uuid4().hex[:8] + "_" + name
                shutil.move(path, os.path.join(target, new_name))
                count += 1
        added[c] = count
    return added


def count_new_images(new_data_dir):
    #how many photos are waiting in the "new data" folder
    total = 0
    for _, _, files in os.walk(new_data_dir):
        total += len([f for f in files if f.lower().endswith(ALLOWED_EXT)])
    return total


def should_retrain(new_data_dir, min_images=50):
    #returns true if there are enough new images to justify retraining the model
    return count_new_images(new_data_dir) >= min_images