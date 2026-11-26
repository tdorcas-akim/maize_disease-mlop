import io
import os
import random
import time
import uuid
import sqlite3
from datetime import datetime
import numpy as np
from fastapi.responses import FileResponse
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from typing import Annotated
from PIL import Image
from src.preprocessing import load_class_names, count_new_images, should_retrain
from src.model import get_live_model, retrain_model, evaluate_model
from src.prediction import load_live_model, predict_image

#folders and settings
MODELS_DIR = "models"
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/test"
NEW_DIR = "data/new"
DB_PATH = "uploads.db"
MIN_IMAGES = 50          #automatic trigger: retrain when this many new photos are waiting
AUTO_RETRAIN = True
RETRAIN_EPOCHS = 2

app = FastAPI(title="Maize Disease API")

#record the time when the API starts, so we can report uptime
START_TIME = time.time()

#load the model and class names at startup
class_names = load_class_names(MODELS_DIR + "/class_names.json")
model = load_live_model(MODELS_DIR, len(class_names))

#what the retraining is doing right now
retrain_status = {
    "state": "idle",          #idle, running, done or failed
    "message": "No retraining yet.",
    "result": None,
    "started_at": None,
    "finished_at": None,
}


# Database 
def init_db():
    #create the table that records every uploaded photo
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS uploads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_name TEXT,
        label TEXT,
        uploaded_at TEXT,
        status TEXT)""")
    conn.commit()
    conn.close()


def save_record(file_name, label):
    #save one uploaded photo in the database, with the status "waiting"
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO uploads (file_name, label, uploaded_at, status) VALUES (?, ?, ?, ?)",
                 (file_name, label, datetime.now().isoformat(timespec="seconds"), "waiting"))
    conn.commit()
    conn.close()


def mark_used():
    #after retraining, the waiting photos become "used"
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE uploads SET status = 'used' WHERE status = 'waiting'")
    conn.commit()
    conn.close()


def get_records(limit=20):
    #read the last uploads from the database
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT file_name, label, uploaded_at, status FROM uploads ORDER BY id DESC LIMIT ?",
        (limit,)).fetchall()
    conn.close()
    return [{"file_name": r[0], "label": r[1], "uploaded_at": r[2], "status": r[3]} for r in rows]


init_db()


# Retraining 
def run_retrain():
    #this runs in the background, so the API stays free
    global model
    try:
        result = retrain_model(NEW_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, class_names,
                               MODELS_DIR, RETRAIN_EPOCHS)
        if result.get("status") != "done":
            retrain_status["message"] = "No valid new photos to use."
        else:
            mark_used()
            if result["promoted"]:
                #use the new model right now, no restart needed
                model = load_live_model(MODELS_DIR, len(class_names))
                retrain_status["message"] = "The new model is not worse. It is now live."
            else:
                retrain_status["message"] = "The new model was worse. The old model is kept."
        retrain_status["result"] = result
        retrain_status["state"] = "done"
    except Exception as error:
        retrain_status["state"] = "failed"
        retrain_status["message"] = "Retraining failed: " + str(error)
    retrain_status["finished_at"] = datetime.now().isoformat(timespec="seconds")


def start_retrain(background_tasks):
    #returns True if a new retraining was started
    if retrain_status["state"] == "running":
        return False
    retrain_status["state"] = "running"
    retrain_status["message"] = "Retraining is running..."
    retrain_status["result"] = None
    retrain_status["started_at"] = datetime.now().isoformat(timespec="seconds")
    retrain_status["finished_at"] = None
    background_tasks.add_task(run_retrain)
    return True


# Data insights (numbers for the charts)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
insights_cache = {"key": None, "data": None}


def list_images(folder):
    #the image files inside one folder
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))


def box_stats(values):
    #min, quartiles and max, used to draw a box plot
    q = np.percentile(values, [0, 25, 50, 75, 100])
    names = ["min", "q1", "median", "q3", "max"]
    return {n: round(float(v), 1) for n, v in zip(names, q)}


def color_stats(per_class=60):
    #brightness and green level of a sample of photos, class by class
    rng = random.Random(42)
    result = {}
    for c in class_names:
        files = list_images(os.path.join(TRAIN_DIR, c))
        if len(files) > per_class:
            files = rng.sample(files, per_class)
        brightness, green = [], []
        for name in files:
            img = Image.open(os.path.join(TRAIN_DIR, c, name)).convert("RGB").resize((64, 64))
            arr = np.array(img, dtype="float32")
            brightness.append(arr.mean())
            green.append(arr[:, :, 1].mean())
        if brightness:
            result[c] = {"brightness": box_stats(brightness), "green": box_stats(green)}
    return result


# Endpoints
@app.get("/uptime")
def uptime():
    #return the uptime of the API and the version of the model currently in use
    live = get_live_model(MODELS_DIR)
    return {
        "status": "running",
        "uptime_seconds": int(time.time() - START_TIME),
        "model_version": live["version"],
        "model_file": live["file"],
        "waiting_photos": count_new_images(NEW_DIR),
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    #predict the disease class of the uploaded image file
    data = file.file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()                     #check if it is a valid image
    except Exception:
        raise HTTPException(status_code=400, detail="This file is not a valid image.")
    result = predict_image(image, model, class_names)
    #warn the user when the model is not sure
    if result["confidence"] < 80:
        result["warning"] = "Low confidence. Please use a clear photo of a maize leaf."
    return result


@app.post("/upload")
def upload(background_tasks: BackgroundTasks,
           label: Annotated[str, Form()],
           files: Annotated[list[UploadFile], File()]):
    #many photos of ONE class (the user chooses the class in "label")
    if label not in class_names:
        raise HTTPException(status_code=400, detail="Unknown class. Use one of: " + ", ".join(class_names))

    folder = os.path.join(NEW_DIR, label)
    os.makedirs(folder, exist_ok=True)

    saved = 0
    rejected = []
    for f in files:
        try:
            image = Image.open(io.BytesIO(f.file.read()))
            image.load()                                     #is it a real image?
            image = image.convert("RGB").resize((224, 224))  #preprocessing
        except Exception:
            rejected.append(f.filename)
            continue
        new_name = uuid.uuid4().hex[:8] + ".jpg"
        image.save(os.path.join(folder, new_name), "JPEG")
        save_record(new_name, label)
        saved += 1

    #the automatic trigger
    started = False
    if AUTO_RETRAIN and should_retrain(NEW_DIR, MIN_IMAGES):
        started = start_retrain(background_tasks)

    return {"saved": saved, "rejected": rejected,
            "waiting_photos": count_new_images(NEW_DIR),
            "auto_retrain_started": started}


@app.post("/retrain")
def retrain(background_tasks: BackgroundTasks):
    #the retrain button: start retraining now
    if count_new_images(NEW_DIR) == 0:
        raise HTTPException(status_code=400, detail="No new photos. Upload photos first.")
    if not start_retrain(background_tasks):
        raise HTTPException(status_code=409, detail="Retraining is already running.")
    return {"message": "Retraining started. Check /retrain/status."}


@app.get("/retrain/status")
def status():
    #tell the user if the retraining is running, done or failed
    return {**retrain_status, "waiting_photos": count_new_images(NEW_DIR)}


@app.get("/uploads")
def uploads():
    #the last uploads saved in the database
    return get_records()


@app.get("/evaluate")
def evaluate():
    #test the live model on the test folder and return all the metrics
    return evaluate_model(model, TEST_DIR, class_names, save_path=MODELS_DIR + "/metrics.json")


@app.get("/", include_in_schema=False)
def home():
    #the web page
    return FileResponse("static/index.html")


@app.get("/visualizations")
def visualizations():
    #the numbers for the 3 charts: class balance, brightness and green level
    counts = {}
    for c in class_names:
        counts[c] = {
            "train": len(list_images(os.path.join(TRAIN_DIR, c))),
            "val": len(list_images(os.path.join(VAL_DIR, c))),
            "test": len(list_images(os.path.join(TEST_DIR, c))),
        }
    #calculate again only when the number of train photos changed
    key = sum(v["train"] for v in counts.values())
    if insights_cache["key"] != key:
        insights_cache["data"] = color_stats()
        insights_cache["key"] = key
    return {"classes": class_names, "counts": counts, "colors": insights_cache["data"]}