import os
import numpy as np
from src.model import build_model, get_live_model
from src.preprocessing import prepare_image


def load_trained_model(model_path="models/maize_model.h5", num_classes=4):
    #build the model and load the saved weights
    model = build_model(num_classes)
    model.load_weights(model_path)
    return model


def load_live_model(models_dir="models", num_classes=4):
    #load the live model (the one currently in production) and return it
    live = get_live_model(models_dir)
    return load_trained_model(os.path.join(models_dir, live["file"]), num_classes)


def predict_image(image, model, class_names):
    #image is a PIL image, model is a tf.keras.Model
    array = prepare_image(image)
    probs = model.predict(array, verbose=0)[0]
    best = int(np.argmax(probs))

    return {
        "disease": class_names[best],
        "confidence": round(float(probs[best]) * 100, 2),
        "all_probabilities": {
            name: round(float(p) * 100, 2)
            for name, p in zip(class_names, probs)
        },
    }