import os
import json
import numpy as np
import tensorflow as tf
import shutil
import random
from tensorflow.keras import layers
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from src.preprocessing import load_dataset, get_class_weights, add_new_photos, is_valid_image


def build_model(num_classes=4):
    #a simple transfer learning model based on MobileNetV2 with data augmentation and dropout
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
    ], name="augmentation")

    #the model already knows how to see shapes and colors
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = augment(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def evaluate_model(model, test_dir, class_names, save_path=None):
    #test the model on the test set and return all the metrics
    test_ds = load_dataset(test_dir, class_names)

    real = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])
    predicted = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    loss, accuracy = model.evaluate(test_ds, verbose=0)

    labels = list(range(len(class_names)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        real, predicted, labels=labels, zero_division=0)

    results = {
        "accuracy": round(float(accuracy), 4),
        "loss": round(float(loss), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": {},
        "confusion_matrix": confusion_matrix(real, predicted, labels=labels).tolist(),
    }
    for i, name in enumerate(class_names):
        results["per_class"][name] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
        }

    if save_path:
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
    return results


def train_model(train_dir, val_dir, test_dir, class_names, model_path, epochs=15):
    #train a new model from the start
    train_ds = load_dataset(train_dir, class_names, shuffle=True)
    val_ds = load_dataset(val_dir, class_names)
    class_weight = get_class_weights(train_dir, class_names)

    model = build_model(len(class_names))

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_path, monitor="val_loss", save_best_only=True)

    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              class_weight=class_weight, callbacks=[early_stop, checkpoint])

    model.save(model_path)
    return evaluate_model(model, test_dir, class_names)


def get_live_model(models_dir="models"):
    #does the live model exist? If so, return its version and file name. Otherwise, return the default model.
    path = os.path.join(models_dir, "live_model.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"version": 1, "file": "maize_model.h5"}

def make_retrain_folder(new_data_dir, train_dir, class_names, old_per_class=30):
    #make a small folder with all the new photos and a few old photos
    small_dir = "data/_retrain_tmp"
    shutil.rmtree(small_dir, ignore_errors=True)
    for c in class_names:
        target = os.path.join(small_dir, c)
        os.makedirs(target)

        #all the new photos of this class
        new_folder = os.path.join(new_data_dir, c)
        if os.path.isdir(new_folder):
            for name in os.listdir(new_folder):
                path = os.path.join(new_folder, name)
                if is_valid_image(path):
                    shutil.copy(path, os.path.join(target, "new_" + name))

        #a few old photos, so the model does not forget the old data
        old_folder = os.path.join(train_dir, c)
        old_files = sorted(os.listdir(old_folder))
        for name in random.sample(old_files, min(old_per_class, len(old_files))):
            shutil.copy(os.path.join(old_folder, name), os.path.join(target, "old_" + name))
    return small_dir

def retrain_model(new_data_dir, train_dir, val_dir, test_dir, class_names,
                  models_dir="models", epochs=5):
    #1. make the small training folder (before the new photos are moved)
    small_dir = make_retrain_folder(new_data_dir, train_dir, class_names)

    #2. move the new photos into the train folder, so the next retrain keeps them
    added = add_new_photos(new_data_dir, train_dir, class_names)
    if sum(added.values()) == 0:
        shutil.rmtree(small_dir, ignore_errors=True)
        return {"status": "no valid new photos", "promoted": False}

    #3. test the live model (old score)
    live = get_live_model(models_dir)
    live_path = os.path.join(models_dir, live["file"])
    old_model = build_model(len(class_names))
    old_model.load_weights(live_path)
    old_metrics = evaluate_model(old_model, test_dir, class_names)

    #4. copy the live model and train the copy on the small folder
    new_model = build_model(len(class_names))
    new_model.load_weights(live_path)
    #small learning rate so the model doesn't forget what it knows
    new_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                      loss="categorical_crossentropy", metrics=["accuracy"])

    train_ds = load_dataset(small_dir, class_names, shuffle=True)
    val_ds = load_dataset(val_dir, class_names)
    class_weight = get_class_weights(small_dir, class_names)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True)

    new_model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                  class_weight=class_weight, callbacks=[early_stop], verbose=0)
    shutil.rmtree(small_dir, ignore_errors=True)

    #5. test the new model (new score)
    new_metrics = evaluate_model(new_model, test_dir, class_names)

    #6. keep the new model only if the macro F1 is not worse
    promoted = new_metrics["macro_f1"] >= old_metrics["macro_f1"]
    if promoted:
        version = live["version"] + 1
        file_name = "maize_model_v" + str(version) + ".h5"
        new_model.save(os.path.join(models_dir, file_name))
        with open(os.path.join(models_dir, "live_model.json"), "w") as f:
            json.dump({"version": version, "file": file_name}, f, indent=2)
        with open(os.path.join(models_dir, "metrics.json"), "w") as f:
            json.dump(new_metrics, f, indent=2)

    return {"status": "done", "promoted": promoted, "new_photos": added,
            "old_metrics": old_metrics, "new_metrics": new_metrics}