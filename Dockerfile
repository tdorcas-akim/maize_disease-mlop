#use python 3.13, the same as my computer
FROM python:3.13-slim

#work inside the /app folder
WORKDIR /app

#install the libraries first (docker keeps this step in memory)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#make a normal user (hugging face runs the app as user 1000) and let it write in /app
RUN useradd -m -u 1000 user && chown user:user /app

#copy the code, the web page, the model and the photos
COPY --chown=user:user api.py .
COPY --chown=user:user src ./src
COPY --chown=user:user models ./models
COPY --chown=user:user static ./static
COPY --chown=user:user data ./data

#from now on, run as the normal user
USER user

#download the imagenet weights now, so the app does not need internet when it starts
RUN python -c "import tensorflow as tf; tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')"

#the API listens on port 8000
EXPOSE 8000

#start the API without reload
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]