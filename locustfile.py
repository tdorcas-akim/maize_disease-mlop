from locust import HttpUser, task, between

class MaizeUser(HttpUser):
    wait_time = between(1, 2)

    def on_start(self):
        #read the photo one time, when the user starts
        with open("test_photos/leaf.jpg", "rb") as f:
            self.photo = f.read()

    @task(3)
    def predict(self):
        self.client.post("/predict", files={"file": ("leaf.jpg", self.photo, "image/jpeg")})

    @task(1)
    def uptime(self):
        self.client.get("/uptime")