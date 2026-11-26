# Maize Leaf Disease Classification

A web app that looks at a photo of a maize leaf and says if it is Healthy, Blight, Common Rust or Gray Leaf Spot. You can also upload new photos and train the model again with them.

## Links

- Deployment: Docker (see "Run it with Docker" and "Deployment" below)
- Video demo (YouTube): 

## Dataset

I used the [Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset) from Kaggle (made from PlantVillage and PlantDoc). It has 4188 photos in 4 classes:

| Class | Photos |
|---|---|
| Blight | 1146 |
| Common Rust | 1306 |
| Gray Leaf Spot | 574 |
| Healthy | 1162 |

I split the photos into train (2931), validation (628) and test (629). The `data/` folder has `train/`, `val/` and `test/`. The validation set is used for early stopping. Gray Leaf Spot has the fewest photos so I used class weights when training.

Please credit the original authors:

- Singh D, Jain N, Jain P, Kayal P, Kumawat S, Batra N. PlantDoc: a dataset for visual plant disease detection. ACM IKDD CoDS and COMAD, 2020.
- Arun Pandian J, Gopal G (2019). Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network. Mendeley Data, V1, doi: 10.17632/tywbtsjrjv.1

## Model

The model uses MobileNetV2 (transfer learning, frozen base) with data augmentation, dropout (0.3) and early stopping. I trained it on Google Colab. The full steps (data download, preprocessing, charts, training, testing) are in the notebook: `notebook/maize_disease_ml_pipeline.ipynb`. The model file is `models/maize_model.h5`.

Results on the test set:

- Accuracy: **91.41%**
- Loss: **0.2172**
- Macro F1: **0.8925**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Blight | 0.882 | 0.826 | 0.853 |
| Common Rust | 0.960 | 0.969 | 0.964 |
| Gray Leaf Spot | 0.723 | 0.791 | 0.756 |
| Healthy | 0.994 | 1.000 | 0.997 |

Most mistakes (39 out of 54) are between Blight and Gray Leaf Spot because these two diseases look alike. I also tried fine-tuning the last 30 layers. The accuracy went up a little (91.73%) but the loss got worse (0.2418) so I kept the original model.

## What the app does

The app is one web page. Open it and you will see:

- **Top bar:** shows if the API is running, the uptime, the model version, and how many new photos are waiting.
- **Check one leaf:** choose a photo and click "Check this leaf". You get the disease, the confidence, and the percentage for every class. If the model is not sure (under 80%), it shows a warning.
- **What the photos tell us:** 3 charts (photos per class, brightness, green level), each with a short story.
- **Upload new photos:** choose the class, choose many photos, click "Upload".
- **Train the model again:** click "Retrain now". Retraining also starts by itself when 50 new photos are waiting.
- **Test the live model:** click "Evaluate live model" to see the metrics on the test photos.

### API endpoints

| Endpoint | What it does |
|---|---|
| `GET /` | the web page |
| `GET /uptime` | uptime, model version, waiting photos |
| `POST /predict` | predict the class of one photo |
| `POST /upload` | upload many photos of one class |
| `GET /uploads` | the last uploads (from the database) |
| `POST /retrain` | start retraining |
| `GET /retrain/status` | is retraining running, done or failed |
| `GET /evaluate` | metrics of the live model |
| `GET /visualizations` | numbers for the 3 charts |

You can also see all of them at `/docs`.

## How retraining works

1. **Upload:** the user chooses a class and uploads many photos. Each photo is checked, changed to RGB, resized to 224x224 and saved in `data/new/<class>/`. Every upload is also saved in a SQLite database (`uploads.db`) with the file name, class, time and status.
2. **Trigger:** retraining starts when the user clicks "Retrain now", or by itself when 50 or more new photos are waiting.
3. **Training:** the app starts from my own trained model (`maize_model.h5`) and trains a copy with a small learning rate (0.0001) and early stopping. It uses all the new photos and 30 old photos per class, so it is fast and does not forget the old data.
4. **Check:** the old model and the new model are tested on the same test photos.
5. **Decision:** the new model goes live only if its macro F1 is not worse. It is saved as `maize_model_v2.h5` (then v3, and so on) and `models/live_model.json` points to it. The API loads it right away, with no restart.
6. The new photos move into `data/train/`, so the next retraining keeps them.

Example from my test (10 new photos):

| Metric | Old model (v1) | New model (v2) |
|---|---|---|
| Accuracy | 91.41% | 91.57% |
| Loss | 0.2172 | 0.2194 |
| Macro F1 | 0.8925 | 0.8957 |

## How the model is evaluated in production

The "Evaluate live model" button calls `GET /evaluate` on the running server. It tests the live model on the photos in `data/test/` and returns accuracy, loss, macro F1, precision, recall and F1 for each class, and the confusion matrix. The numbers are also saved in `models/metrics.json`. After a retraining, press the button again to compare. The prediction endpoint also warns the user when the confidence is under 80%.

## Folder structure

```
maize_disease-mlop/
├── README.md
├── api.py                  # the API (FastAPI)
├── src/
│   ├── preprocessing.py    # load and prepare photos, new photos, retraining trigger
│   ├── model.py            # build, train, evaluate and retrain the model
│   └── prediction.py       # load the live model and predict one photo
├── static/index.html       # the web page
├── notebook/               # the notebook (Google Colab)
├── data/                   # train, val and test photos
├── models/                 # maize_model.h5, class_names.json, live_model.json, metrics.json
├── Dockerfile
├── docker-compose.yml
├── nginx.conf
├── locustfile.py
├── results_1/2/3_*.csv     # Locust results
├── test_photos/            # photo used by Locust
└── requirements.txt
```

## Run it on your computer

You need Python 3.13.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app
```

Then open http://localhost:8000

## Run it with Docker

One container:

```
docker build -t maize-api .
docker run -p 8000:8000 maize-api
```

Many containers (nginx shares the requests between them). Change the number after `api=`:

```
docker compose up -d --build --scale api=3
```

Then open http://localhost:8000. To stop everything: `docker compose down`

## Locust test

I used Locust to send many users to the app, with 1, 2 and 3 Docker containers behind nginx.

How the test works: each user sends a photo to `/predict` (3 out of every 4 requests) or checks `/uptime` (1 out of 4), then waits 1 to 2 seconds. I used 50 users, 10 new users per second, for 60 seconds. The settings were the same for every run.

```
pip install locust
locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s --csv results_1
```

Results (all requests together):

| Containers | Requests | Failures | Average (ms) | Median (ms) | 95% (ms) | Max (ms) | Requests per second |
|---|---|---|---|---|---|---|---|
| 1 | 755 | 0 | 2297 | 2200 | 4600 | 6605 | 12.71 |
| 2 | 593 | 0 | 3188 | 2500 | 10000 | 13453 | 10.00 |
| 3 | 888 | 0 | 1681 | 1600 | 3700 | 9203 | 15.17 |

What I see:

- There were **no failures** in any test.
- With 3 containers the app was the fastest: more requests per second (15.17 against 12.71 with one container) and a lower average time (1,681 ms against 2,297 ms).
- The test with 2 containers was slower than with 1. I think this is because my laptop is small (8 GB of memory, no GPU), and it runs Docker, nginx, Locust and every TensorFlow container at the same time. The slowest request took 13 seconds. I ran each test only one time, so I cannot be sure.

## Deployment

The app is packaged with Docker, so it runs the same way on any computer or cloud server that has Docker:

- One container: `docker build -t maize-api .` then `docker run -p 8000:8000 maize-api`
- Many containers behind nginx: `docker compose up -d --build --scale api=3` (this is what I tested with Locust, see above)

Then open http://localhost:8000. The web page, the data charts, prediction, upload, retraining and evaluation all run inside the container.

## Limits

- The photos come from PlantVillage and PlantDoc. The model might be weaker on photos taken in a real field.
- Gray Leaf Spot is the weakest class (F1 0.756).
- The new model is chosen with the same test photos each time, so the test result can be a little optimistic after many retrainings.