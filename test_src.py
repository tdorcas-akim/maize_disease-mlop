import os
from PIL import Image
from src.preprocessing import load_class_names
from src.model import evaluate_model
from src.prediction import load_live_model, predict_image

class_names = load_class_names("models/class_names.json")
model = load_live_model("models", len(class_names))

# 1. Predict the first test photo of each class
for c in class_names:
    folder = os.path.join("data", "test", c)
    first_photo = sorted(os.listdir(folder))[0]
    image = Image.open(os.path.join(folder, first_photo))
    print("Real:", c, "->", predict_image(image, model, class_names)["disease"])

# 2. Test the model on the whole test folder
results = evaluate_model(model, "data/test", class_names, save_path="models/metrics.json")
print("Accuracy:", results["accuracy"], "| Macro F1:", results["macro_f1"])