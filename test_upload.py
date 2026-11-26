import os
import requests

folder = "test_photos"
files = []
for name in os.listdir(folder):
    files.append(("files", open(os.path.join(folder, name), "rb")))

#add a text file, it must be rejected
files.append(("files", ("not_an_image.txt", b"hello", "text/plain")))

answer = requests.post("http://127.0.0.1:8000/upload",
                       data={"label": "Blight"}, files=files)
print(answer.json())